
import time
from prometheus_client import start_http_server, Gauge

# Model quality metrics
model_f1 = Gauge(
    "model_f1_score",
    "F1 score of the trained model"
)

model_accuracy = Gauge(
    "model_accuracy",
    "Accuracy of the trained model"
)

# Drift information from the experiment
drifted_columns_share = Gauge(
    "drifted_columns_share",
    "Share of columns detected as drifted"
)

def update_metrics():
    # Values from the actual experiment output.
    model_f1.set(0.833333)
    model_accuracy.set(0.753333)

    # 2 drifted columns out of 21 total columns.
    drifted_columns_share.set(2 / 21)


if __name__ == "__main__":
    update_metrics()

    start_http_server(8000)
    print("Metrics available at http://localhost:8000/metrics")

    while True:
        time.sleep(5)
