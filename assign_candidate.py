import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5002")

client = MlflowClient()

client.set_registered_model_alias(
    "SpamGuardClassifier",
    "candidate",
    "1"
)

print("Candidate alias assigned successfully!")