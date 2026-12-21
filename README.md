# Мониторинг ML-модели

## Описание проекта

Проект демонстрирует мониторинг модели машинного обучения на примере датасета **OpenML Credit-G**.

В рамках работы выполнены:
- загрузка и подготовка данных;
- обучение модели CatBoost;
- оценка качества модели;
- имитация data drift;
- построение отчётов с помощью Evidently;
- анализ fairness по группам;
- экспорт метрик в Prometheus;
- настройка и проверка alert rules.

## Используемые технологии

- Python
- CatBoost
- Pandas
- NumPy
- Scikit-learn
- Evidently
- Prometheus
- prometheus-client
- Docker
- Pytest

## Структура проекта

```text
BPML-HT-4/
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── monitoring.py
│   ├── fairness.py
│   ├── metrics_server.py
│   ├── run_experiment.py
│   └── prometheus.yml
├── tests/
│   └── test_drift.py
├── reports/
│   ├── baseline_report.html
│   ├── drift_report.html
│   └── summary.json
├── .gitignore
├── prometheus.yml
├── alerting_rules.yml
├── requirements.txt
└── README.md
```

Для запуска Prometheus через Docker используется конфигурация `prometheus.yml` из корня проекта.

## Установка и запуск

Создать виртуальное окружение и установить зависимости:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Запустить эксперимент:

```powershell
python src/run_experiment.py
```

После выполнения эксперимента отчёты и сводные метрики сохраняются в директории `reports/`.

## Тестирование

Запустить тесты:

```powershell
python -m pytest -q
```

Проверить синтаксис Python-файлов:

```powershell
python -m compileall src tests
```

## Мониторинг качества модели

Для оценки модели рассчитываются:
- Accuracy;
- F1-score;
- ROC-AUC.

В эксперименте используется `CatBoostClassifier`.

## Имитация Data Drift

Для демонстрации изменений данных выполняется:
- сдвиг возраста на 5 лет;
- изменение распределения целевого класса.

Сравнение исходных и изменённых данных выполняется с помощью Evidently.

Формируются отчёты:
- `baseline_report.html`;
- `drift_report.html`.

## Fairness-анализ

Выполняется сравнение метрик качества модели для групп `female` и `male`.

Рассчитываются:
- F1;
- TPR;
- FPR;
- Selection Rate.

Группы определяются по полю `personal_status`, которое используется как приближение для разделения по полу. Это ограничение необходимо учитывать при интерпретации результатов: полученные различия сами по себе не доказывают наличие дискриминации.

## Prometheus Exporter

Экспортёр читает фактические метрики эксперимента из файла:

```text
reports/summary.json
```

Запуск экспортёра:

```powershell
python src/metrics_server.py
```

Экспортёр запускается в отдельном терминале и предоставляет метрики по адресу:

http://localhost:8000/metrics

Экспортируются:
- `model_f1_score`;
- `model_accuracy`;
- `model_roc_auc`.

## Prometheus

Для запуска Prometheus используется Docker.

В конфигурации `prometheus.yml` настроен сбор метрик с экспортёра:

```yaml
global:
  scrape_interval: 5s

rule_files:
  - "alerting_rules.yml"

scrape_configs:
  - job_name: "bpml_ht4"
    static_configs:
      - targets: ["host.docker.internal:8000"]
```

Запуск контейнера из корня проекта:

```powershell
docker run -d --name prometheus-ht4 -p 9091:9090 `
  -v "${PWD}/prometheus.yml:/etc/prometheus/prometheus.yml" `
  -v "${PWD}/alerting_rules.yml:/etc/prometheus/alerting_rules.yml" `
  prom/prometheus
```

Интерфейс Prometheus:

http://localhost:9091

Статус целей мониторинга:

http://localhost:9091/targets

## Alerting

Настроено правило `ModelF1TooLow`.

Условие:

```promql
model_f1_score < 0.75
```

Параметры:
- порог F1: 0.75;
- период подтверждения: 1 минута;
- severity: warning.

Работа правила проверена экспериментально:
1. При временном пороге `0.90` правило перешло в `PENDING`.
2. После выдержки 1 минуты перешло в `FIRING`.
3. После возврата порога `0.75` состояние стало `OK`.

## Результаты эксперимента

По результатам выполненного запуска:

| Метрика | Значение |
|---|---:|
| Accuracy | 0.7533 |
| F1-score | 0.8333 |
| ROC-AUC | 0.7821 |

Дополнительно подтверждены:
- формирование отчётов Evidently;
- расчёт fairness-метрик;
- доступность метрик через Prometheus Exporter;
- успешный сбор метрик Prometheus;
- корректная работа alert rule;
- успешное выполнение тестов.

## Вывод

В проекте реализован базовый цикл мониторинга ML-модели: оценка качества, имитация drift, анализ fairness, экспорт метрик и настройка оповещений Prometheus.

Результаты позволяют продемонстрировать основные механизмы наблюдения за качеством модели и изменениями входных данных.