from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    metrics = {
        "accuracy": accuracy_score(y, predictions),

        "precision": precision_score(
            y, predictions,
            pos_label="spam",
            zero_division=0
        ),

        "recall": recall_score(
            y, predictions,
            pos_label="spam",
            zero_division=0
        ),

        "f1": f1_score(
            y, predictions,
            pos_label="spam",
            zero_division=0
        )
    }

    return metrics


def print_metrics(metrics):

    for name, value in metrics.items():

        print(f"{name}: {value:.4f}")


def print_confusion_matrix(model, X, y):

    predictions = model.predict(X)

    matrix = confusion_matrix(
        y,
        predictions,
        labels=["ham", "spam"]
    )

    print("\nConfusion Matrix:")
    print(matrix)