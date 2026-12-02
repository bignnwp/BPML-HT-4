import pandas as pd
from src.monitoring import make_drift_scenario, class_share

def test_age_is_shifted_by_five():
    ref = pd.DataFrame({
        "age": [20, 30, 40, 50, 60],
        "class": ["good", "good", "good", "bad", "bad"],
    })
    cur = make_drift_scenario(ref)
    assert (cur["age"] == ref["age"] + 5).all()

def test_target_distribution_is_changed():
    ref = pd.DataFrame({
        "age": list(range(20, 40)),
        "class": ["good"] * 10 + ["bad"] * 10,
    })
    cur = make_drift_scenario(ref)
    assert class_share(cur["class"]) != class_share(ref["class"])
