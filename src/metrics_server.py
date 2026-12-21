
import json
import time
from pathlib import Path

from prometheus_client import start_http_server, Gauge


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_FILE = ROOT / "reports" / "summary.json"

# Model quality metrics
model_f1 = Gauge(
    "model_f1_score",
    "F1 score of the trained model"
)

model_accuracy = Gauge(
    "model_accuracy",
    "Accuracy of the trained model"
)

model_roc_auc = Gauge(
    "model_roc_auc",
    "ROC-AUC score of the trained model"
)


def update_metrics():
    """Read actual experiment metrics from summary.json."""

    if not SUMMARY_FILE.exists():
        print(f"Waiting for {SUMMARY_FILE}")
        return

    try:
        with SUMMARY_FILE.open("r", encoding="utf-8") as file:
            summary = json.load(file)

        metrics = summary["holdout_metrics"]

        model_f1.set(float(metrics["f1"]))
        model_accuracy.set(float(metrics["accuracy"]))
        model_roc_auc.set(float(metrics["roc_auc"]))

        print(
            "Prometheus metrics updated: "
            f"F1={metrics['f1']:.4f}, "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    except (KeyError, ValueError, json.JSONDecodeError) as error:
        print(f"Error reading metrics: {error}")


if __name__ == "__main__":
    start_http_server(8000)

    print("Metrics available at http://localhost:8000/metrics")

    while True:
        update_metrics()
        time.sleep(5)
