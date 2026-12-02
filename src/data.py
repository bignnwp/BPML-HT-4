from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import pandas as pd

TARGET = "class"

def load_credit_g():
    """Load German Credit (credit-g) as a pandas DataFrame."""
    bunch = fetch_openml("credit-g", version=1, as_frame=True)
    frame = bunch.frame.copy()

    # OpenML target is normally included as `class`.
    if TARGET not in frame.columns:
        frame[TARGET] = bunch.target

    frame[TARGET] = frame[TARGET].astype(str)

    # Вывод распределения групп для fairness
    print("\nРаспределение personal_status:")
    print(frame["personal_status"].value_counts())

    return frame

def split_data(frame, test_size=0.30, random_state=42):
    X = frame.drop(columns=[TARGET])
    y = frame[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )