import joblib
import mlflow
import mlflow.sklearn
import time

from pathlib import Path

from training.load_data import load_datasets

from training.model import (
    create_naive_bayes,
    create_logistic_regression
)

from training.evaluate import (
    evaluate_model,
    print_metrics
)

from training.tracking import (
    setup_mlflow,
    get_git_commit,
    get_dataset_version
)


def main():

    setup_mlflow()

    train, validation, test = load_datasets()

    X_train = train["message"]
    y_train = train["label"]

    X_validation = validation["message"]
    y_validation = validation["label"]

    models = {
        "naive_bayes": create_naive_bayes(),

        "logistic_regression":
            create_logistic_regression()
    }

    best_model = None
    best_model_name = None
    best_run_id = None
    best_f1 = -1

    for name, model in models.items():

        with mlflow.start_run(run_name=name) as run:

            print("\nTraining:", name)

            # Log dataset and code information

            mlflow.log_param("algorithm", name)

            mlflow.log_param(
                "git_commit",
                get_git_commit()
            )

            mlflow.log_param(
                "dataset_hash",
                get_dataset_version()
            )

            mlflow.log_param(
                "training_records",
                len(train)
            )

            mlflow.log_param(
                "validation_records",
                len(validation)
            )

            # Log hyperparameters

            params = model.get_params()

            for key, value in params.items():

                if "__" in key:

                    mlflow.log_param(key, str(value))

            # Train model

            start_time = time.time()

            model.fit(X_train, y_train)

            duration = time.time() - start_time

            mlflow.log_metric(
                "training_duration_seconds",
                duration
            )

            # Evaluate model

            metrics = evaluate_model(
                model,
                X_validation,
                y_validation
            )

            print_metrics(metrics)

            for key, value in metrics.items():

                mlflow.log_metric(
                    "validation_" + key,
                    value
                )

            # Save model to MLflow

            mlflow.sklearn.log_model(
                model,
                artifact_path="model"
            )

            # Select best model

            if metrics["f1"] > best_f1:

                best_f1 = metrics["f1"]
                best_model = model
                best_model_name = name
                best_run_id = run.info.run_id

    # Save best model locally

    Path("models").mkdir(exist_ok=True)

    joblib.dump(
        best_model,
        "models/spam_model.joblib"
    )

    # Mark selected run

    client = mlflow.tracking.MlflowClient()

    client.set_tag(
        best_run_id,
        "selected_model",
        "true"
    )

    print("\nBest model:", best_model_name)
    print("Validation F1:", best_f1)
    print("Best run ID:", best_run_id)

    print("\nExperiment tracking completed!")


if __name__ == "__main__":
    main()