import mlflow
import mlflow.sklearn
import numpy as np
import time

from mlflow.tracking import MlflowClient

from training.load_data import load_datasets
from training.model import (
    create_naive_bayes,
    create_logistic_regression
)
from training.evaluate import evaluate_model, print_metrics
from training.tracking import (
    setup_mlflow,
    get_git_commit,
    get_dataset_version
)

MODEL_NAME = "SpamGuardClassifier"


def main():

    setup_mlflow()

    client = MlflowClient()

    train, validation, _ = load_datasets()

    X_train = train["message"]
    y_train = train["label"]

    X_val = validation["message"]
    y_val = validation["label"]

    # Load the existing champion

    champion_version = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    ).version

    champion = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{champion_version}"
    )

    champion_metrics = evaluate_model(
        champion, X_val, y_val
    )

    print("\nCurrent champion:", champion_version)
    print_metrics(champion_metrics)

    # Define candidate configurations

    naive_bayes = create_naive_bayes()

    naive_bayes.set_params(
        classifier__alpha=0.1
    )

    logistic_regression = create_logistic_regression()

    logistic_regression.set_params(
        classifier__C=10,
        tfidf__min_df=1
    )

    models = {
        "naive_bayes": naive_bayes,
        "logistic_regression": logistic_regression
    }

    best_f1 = -1
    best_uri = None
    best_metrics = None

    # Train candidates

    for name, model in models.items():

        with mlflow.start_run(
            run_name=name + "_retrained"
        ):

            print("\nRetraining:", name)

            mlflow.log_param("algorithm", name)
            mlflow.log_param("dataset_hash", get_dataset_version())
            mlflow.log_param("git_commit", get_git_commit())
            mlflow.log_param("training_records", len(train))

            for key, value in model.get_params().items():

                if "__" in key:
                    mlflow.log_param(key, str(value))

            start = time.time()

            model.fit(X_train, y_train)

            mlflow.log_metric(
                "training_duration_seconds",
                time.time() - start
            )

            probabilities = model.predict_proba(X_val)

            if not np.isfinite(probabilities).all():
                raise ValueError("Invalid model probabilities")

            metrics = evaluate_model(
                model, X_val, y_val
            )

            print_metrics(metrics)

            for key, value in metrics.items():

                mlflow.log_metric(
                    "validation_" + key,
                    value
                )

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=[
                    "Claim your free prize!",
                    "Are you coming home tonight?"
                ]
            )

            if metrics["f1"] > best_f1:

                best_f1 = metrics["f1"]
                best_uri = model_info.model_uri
                best_metrics = metrics

    # Register the best candidate

    registered = mlflow.register_model(
        model_uri=best_uri,
        name=MODEL_NAME
    )

    candidate_version = registered.version

    client.set_registered_model_alias(
        MODEL_NAME,
        "candidate",
        candidate_version
    )

    print("\nCandidate version:", candidate_version)
    print_metrics(best_metrics)

    # Quality gates

    checks = {
        "F1 improvement":
            best_metrics["f1"] > champion_metrics["f1"],

        "Minimum precision":
            best_metrics["precision"] >= 0.90,

        "Minimum recall":
            best_metrics["recall"] >= 0.90,

        "Minimum accuracy":
            best_metrics["accuracy"] >= 0.95
    }

    print("\nQuality gate results:")

    for name, passed in checks.items():

        print(name, ":", "PASS" if passed else "FAIL")

        client.set_model_version_tag(
            MODEL_NAME,
            candidate_version,
            name.lower().replace(" ", "_"),
            str(passed)
        )

    # Promote or reject the candidate

    if all(checks.values()):

        client.set_registered_model_alias(
            MODEL_NAME,
            "previous_champion",
            champion_version
        )

        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            candidate_version
        )

        client.set_model_version_tag(
            MODEL_NAME,
            candidate_version,
            "approval_status",
            "approved"
        )

        print("\nCandidate promoted!")
        print("New champion:", candidate_version)

    else:

        client.set_model_version_tag(
            MODEL_NAME,
            candidate_version,
            "approval_status",
            "rejected"
        )

        print("\nCandidate rejected.")
        print("Champion remains:", champion_version)


if __name__ == "__main__":
    main()