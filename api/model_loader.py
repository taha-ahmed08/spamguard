import os
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient


MODEL_NAME = "SpamGuardClassifier"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5002"
)


def load_champion():

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    champion = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    version = champion.version

    model_uri = f"models:/{MODEL_NAME}/{version}"

    model = mlflow.sklearn.load_model(model_uri)

    print("Champion model loaded successfully!")
    print("Model version:", version)

    return model, version