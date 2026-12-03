import os
import sys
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

    if len(sys.argv) > 1:

        previous_version = sys.argv[1]

    else:

        previous_version = client.get_model_version_by_alias(
            MODEL_NAME,
            "previous_champion"
        ).version

    client.get_model_version(
        MODEL_NAME,
        previous_version
    )

    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        previous_version
    )

    print("Champion restored to:", previous_version)


if __name__ == "__main__":
    main()