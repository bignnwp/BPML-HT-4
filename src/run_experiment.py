from pathlib import Path
import json
import pandas as pd

from src.data import load_credit_g, split_data, TARGET
from src.model import train_model, evaluate
from src.monitoring import run_drift_report, make_drift_scenario, class_share
from src.fairness import calculate_fairness

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

def main():
    REPORTS.mkdir(exist_ok=True)
    data = load_credit_g()
    X_train, X_test, y_train, y_test = split_data(data)
    model = train_model(X_train, y_train)

    # Reference/current samples are kept at equal size and include the target
    # so Evidently can monitor both feature and target distribution changes.
    reference = X_test.copy().reset_index(drop=True)
    reference[TARGET] = y_test.reset_index(drop=True).astype(str)

    # Baseline control: compare two random halves of the held-out population.
    baseline = reference.sample(frac=1.0, random_state=7).reset_index(drop=True)
    midpoint = len(baseline) // 2
    baseline_ref, baseline_cur = baseline.iloc[:midpoint], baseline.iloc[midpoint:]
    run_drift_report(baseline_ref, baseline_cur, REPORTS / "baseline_report.html")

    # Drift scenario: +5 years to age and target prior shift.
    current = make_drift_scenario(reference)
    run_drift_report(reference, current, REPORTS / "drift_report.html")

    quality = evaluate(model, X_test, y_test)
    summary = {
        "dataset": "OpenML credit-g",
        "model": "CatBoostClassifier",
        "n_rows": int(len(data)),
        "n_features": int(data.drop(columns=[TARGET]).shape[1]),
        "age_shift_years": 5,
        "reference_class_share": class_share(reference[TARGET]),
        "current_class_share": class_share(current[TARGET]),
        "target_distribution_changed": class_share(reference[TARGET]) != class_share(current[TARGET]),
        "holdout_metrics": quality,
        "reports": ["baseline_report.html", "drift_report.html"],
        "note": "See Evidently HTML report for per-column drift tests and aggregate drift decision."
    }
    (REPORTS / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    y_pred = model.predict(X_test).ravel()

    fairness_results = calculate_fairness(
        X_test,
        y_test,
        y_pred,
        reports_dir=REPORTS
    )
    
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nHTML reports saved to: {REPORTS}")

if __name__ == "__main__":
    main()
