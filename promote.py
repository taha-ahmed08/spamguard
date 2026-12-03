import json
import os
import mlflow

from mlflow.tracking import MlflowClient

MODEL_NAME = "SpamGuardClassifier"


def main():

    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5002"
        )
    )

    client = MlflowClient()

    with open("reports/deployment_decision.json") as file:

        decision = json.load(file)

    if not decision["approved"]:

        print("Candidate rejected. No promotion needed.")
        return

    current = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    ).version

    if str(current) != decision["previous_champion"]:

        raise RuntimeError(
            "Champion changed during evaluation."
        )

    client.set_registered_model_alias(
        MODEL_NAME,
        "previous_champion",
        current
    )

    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        decision["candidate_version"]
    )

    print("New champion:", decision["candidate_version"])


if __name__ == "__main__":
    main()