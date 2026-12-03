import joblib
from pathlib import Path

from training.load_data import load_datasets

from training.model import (
    create_naive_bayes,
    create_logistic_regression
)

from training.evaluate import (
    evaluate_model,
    print_metrics,
    print_confusion_matrix
)


def main():

    train, validation, test = load_datasets()

    X_train = train["message"]
    y_train = train["label"]

    X_validation = validation["message"]
    y_validation = validation["label"]

    X_test = test["message"]
    y_test = test["label"]

    models = {
        "naive_bayes": create_naive_bayes(),

        "logistic_regression":
            create_logistic_regression()
    }

    best_model = None
    best_model_name = None
    best_f1 = -1

    for name, model in models.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model,
            X_validation,
            y_validation
        )

        print_metrics(metrics)

        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]
            best_model = model
            best_model_name = name

    print("\nBest model:", best_model_name)
    print("Validation F1:", best_f1)

    print("\nFinal test results:")

    test_metrics = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    print_metrics(test_metrics)

    print_confusion_matrix(
        best_model,
        X_test,
        y_test
    )

    Path("models").mkdir(exist_ok=True)

    joblib.dump(
        best_model,
        "models/spam_model.joblib"
    )

    print("\nModel saved successfully!")


if __name__ == "__main__":
    main()