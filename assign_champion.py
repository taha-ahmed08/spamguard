import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri(
    "http://127.0.0.1:5002"
)

client = MlflowClient()

MODEL_NAME = "SpamGuardClassifier"
MODEL_VERSION = "2"

client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    MODEL_VERSION
)

client.set_model_version_tag(
    MODEL_NAME,
    MODEL_VERSION,
    "approval_status",
    "approved"
)

champion = client.get_model_version_by_alias(
    MODEL_NAME,
    "champion"
)

print("Champion alias assigned successfully!")
print("Model:", champion.name)
print("Version:", champion.version)
print("Run ID:", champion.run_id)