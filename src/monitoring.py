from pathlib import Path
import json
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

def run_drift_report(reference: pd.DataFrame, current: pd.DataFrame, output_path):
    """Create an Evidently data drift HTML report."""
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=reference, current_data=current)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_path))
    return snapshot

def make_drift_scenario(reference: pd.DataFrame, random_state=42):
    """Copy the reference sample, shift age by +5 and rebalance target labels."""
    current = reference.copy().reset_index(drop=True)
    if "age" not in current.columns:
        raise ValueError("Expected numeric feature 'age' in credit-g dataset")
    current["age"] = pd.to_numeric(current["age"]) + 5

    # Deliberately change the target class prior while keeping row count fixed.
    # This is a label/prior-shift stress scenario, not feature manipulation.
    if "class" in current.columns:
        rng = __import__("numpy").random.default_rng(random_state)
        labels = current["class"].astype(str).to_numpy()
        n = len(labels)
        # Aim for 80% good / 20% bad, preserving the existing label values.
        unique = list(pd.unique(labels))
        if len(unique) == 2:
            majority_label = "good" if "good" in unique else unique[0]
            minority_label = [x for x in unique if x != majority_label][0]
            n_major = int(0.8 * n)
            new_labels = [majority_label] * n_major + [minority_label] * (n - n_major)
            rng.shuffle(new_labels)
            current["class"] = new_labels
    return current

def class_share(series):
    return series.astype(str).value_counts(normalize=True).to_dict()
