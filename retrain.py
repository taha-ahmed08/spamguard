import mlflow
import mlflow.sklearn
import numpy as np
import time
import json

from pathlib import Path
from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature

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
                raise ValueError("Invalid probabilities")

            metrics = evaluate_model(
                model, X_val, y_val
            )

            print_metrics(metrics)

            for key, value in metrics.items():

                mlflow.log_metric(
                    "validation_" + key,
                    value
                )

            example = np.array([
                "Claim your free prize!",
                "Are you coming home tonight?"
            ])

            signature = infer_signature(
                example,
                model.predict(example)
            )

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=example
            )

            if metrics["f1"] > best_f1:

                best_f1 = metrics["f1"]
                best_uri = model_info.model_uri
                best_metrics = metrics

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

    checks = {
        "f1_improvement":
            best_metrics["f1"] > champion_metrics["f1"],

        "minimum_precision":
            best_metrics["precision"] >= 0.90,

        "minimum_recall":
            best_metrics["recall"] >= 0.90,

        "minimum_accuracy":
            best_metrics["accuracy"] >= 0.95
    }

    print("\nQuality gate results:")

    for name, passed in checks.items():

        print(name, ":", "PASS" if passed else "FAIL")

        client.set_model_version_tag(
            MODEL_NAME,
            candidate_version,
            name,
            str(passed)
        )

    approved = all(checks.values())

    client.set_model_version_tag(
        MODEL_NAME,
        candidate_version,
        "approval_status",
        "approved" if approved else "rejected"
    )

    decision = {
        "approved": approved,
        "previous_champion": str(champion_version),
        "candidate_version": str(candidate_version),
        "dataset_hash": get_dataset_version(),
        "champion_metrics": champion_metrics,
        "candidate_metrics": best_metrics,
        "quality_gates": checks
    }

    Path("reports").mkdir(exist_ok=True)

    with open("reports/deployment_decision.json", "w") as file:

        json.dump(decision, file, indent=4)

    print("\nCandidate:", candidate_version)
    print("Approved:", approved)

    if approved:
        print("Candidate ready for deployment.")
    else:
        print("Candidate rejected. Champion unchanged.")


if __name__ == "__main__":
    main()