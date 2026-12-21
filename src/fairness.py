
import pandas as pd
from sklearn.metrics import (
    f1_score,
    confusion_matrix
)


def calculate_fairness(X_test, y_test, y_pred):
    # Группировка по personal_status
    status = (
        X_test["personal_status"]
        .astype(str)
        .str.lower()
    )

    groups = pd.Series(
        "unknown",
        index=X_test.index
    )


    groups[status.str.startswith("female")] = "female"
    groups[status.str.startswith("male")] = "male"


    result = []

    y_true = pd.Series(
        y_test, index=X_test.index
    ).astype(str).str.lower()

    y_pred = pd.Series(
        y_pred, index=X_test.index
    ).astype(str).str.lower()

    for group in ["female", "male"]:
        mask = groups == group

        yt = y_true[mask]
        yp = y_pred[mask]

        if len(yt) == 0:
            continue

        # Положительный класс — bad
        actual = (yt == "bad").astype(int)
        predicted = (yp == "bad").astype(int)

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ).ravel()

        tpr = tp / (tp + fn) if tp + fn else 0
        fpr = fp / (fp + tn) if fp + tn else 0

        f1 = f1_score(
            actual,
            predicted,
            zero_division=0
        )

        selection_rate = predicted.mean()

        result.append({
            "group": group,
            "n": len(yt),
            "F1": f1,
            "TPR": tpr,
            "FPR": fpr,
            "selection_rate": selection_rate
        })

    result = pd.DataFrame(result)

    print(result.to_string(index=False))

    return result
