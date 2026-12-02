from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import numpy as np
import pandas as pd

def train_model(X_train: pd.DataFrame, y_train):
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    model = CatBoostClassifier(
        iterations=400,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="F1",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(X_train, y_train, cat_features=cat_cols)
    return model

def evaluate(model, X, y):
    pred = model.predict(X).reshape(-1)
    classes = list(model.classes_)
    positive = classes[-1]
    y_bin = (pd.Series(y).astype(str).to_numpy() == str(positive)).astype(int)
    proba = model.predict_proba(X)[:, classes.index(positive)]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, pos_label=positive)),
        "roc_auc": float(roc_auc_score(y_bin, proba)),
    }
