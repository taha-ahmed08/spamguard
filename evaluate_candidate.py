import mlflow
import mlflow.sklearn

from training.load_data import load_datasets

from training.evaluate import (
    evaluate_model,
    print_metrics,
    print_confusion_matrix
)


def main():

    mlflow.set_tracking_uri(
        "http://127.0.0.1:5002"
    )

    model = mlflow.sklearn.load_model(
        "models:/SpamGuardClassifier@candidate"
    )

    _, _, test = load_datasets()

    X_test = test["message"]
    y_test = test["label"]

    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    print("\nCandidate test results:")

    print_metrics(metrics)

    print_confusion_matrix(
        model,
        X_test,
        y_test
    )


if __name__ == "__main__":
    main()