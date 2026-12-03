import mlflow
import mlflow.sklearn
import joblib
import time

from pathlib import Path

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from sklearn.metrics import make_scorer, f1_score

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

    train, validation, _ = load_datasets()

    X_train = train["message"]
    y_train = train["label"]

    X_validation = validation["message"]
    y_validation = validation["label"]

    # Cross-validation configuration

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scorer = make_scorer(
        f1_score,
        pos_label="spam",
        zero_division=0
    )

    # Hyperparameter configurations

    configurations = {

        "naive_bayes": {

            "model": create_naive_bayes(),

            "params": {
                "classifier__alpha": [0.1, 0.5, 1.0],
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [1, 2]
            }
        },

        "logistic_regression": {

            "model": create_logistic_regression(),

            "params": {
                "classifier__C": [0.1, 1, 10],
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [1, 2]
            }
        }
    }

    best_model = None
    best_run_id = None
    best_name = None
    best_f1 = -1

    for name, config in configurations.items():

        with mlflow.start_run(
            run_name=name + "_tuned"
        ) as run:

            print("\nTuning:", name)

            # Hyperparameter search

            search = GridSearchCV(
                estimator=config["model"],
                param_grid=config["params"],
                scoring=scorer,
                cv=cv,
                n_jobs=1,
                verbose=1,
                error_score="raise"
            )

            start = time.time()

            search.fit(X_train, y_train)

            duration = time.time() - start

            # Retrieve the best configuration

            model = search.best_estimator_

            # Evaluate on validation data

            metrics = evaluate_model(
                model,
                X_validation,
                y_validation
            )

            # Log experiment information

            mlflow.log_param("algorithm", name)
            mlflow.log_param("dataset_hash", get_dataset_version())
            mlflow.log_param("git_commit", get_git_commit())
            mlflow.log_param("training_records", len(train))
            mlflow.log_param("validation_records", len(validation))
            mlflow.log_param("cv_folds", 5)

            mlflow.log_param(
                "search_combinations",
                len(search.cv_results_["params"])
            )

            # Log model hyperparameters

            for key, value in model.get_params().items():

                if "__" in key:
                    mlflow.log_param(key, str(value))

            # Log cross-validation results

            mlflow.log_metric(
                "cv_mean_f1",
                search.best_score_
            )

            mlflow.log_metric(
                "cv_std_f1",
                search.cv_results_["std_test_score"][
                    search.best_index_
                ]
            )

            mlflow.log_metric(
                "training_duration_seconds",
                duration
            )

            # Log validation metrics

            for key, value in metrics.items():

                mlflow.log_metric(
                    "validation_" + key,
                    value
                )

            # Log all grid search results

            mlflow.log_dict(
                {
                    "results": [
                        {
                            "params": params,
                            "mean_f1": float(mean),
                            "std_f1": float(std)
                        }
                        for params, mean, std in zip(
                            search.cv_results_["params"],
                            search.cv_results_["mean_test_score"],
                            search.cv_results_["std_test_score"]
                        )
                    ]
                },
                "grid_search_results.json"
            )

            # Save trained model to MLflow

            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=[
                    "Claim your free prize!",
                    "Are you coming home tonight?"
                ]
            )

            # Display results

            print("\nBest parameters:")
            print(search.best_params_)

            print("\nCross-validation F1:")
            print(search.best_score_)

            print("\nValidation results:")
            print_metrics(metrics)

            # Select best tuned model

            if metrics["f1"] > best_f1:

                best_f1 = metrics["f1"]
                best_model = model
                best_name = name
                best_run_id = run.info.run_id

    # Save best tuned model locally

    Path("models").mkdir(exist_ok=True)

    joblib.dump(
        best_model,
        "models/tuned_model.joblib"
    )

    # Mark winning run

    client = mlflow.tracking.MlflowClient()

    client.set_tag(
        best_run_id,
        "best_tuned_model",
        "true"
    )

    print("\nBest tuned model:", best_name)
    print("Validation F1:", best_f1)
    print("Best run ID:", best_run_id)
    print("Hyperparameter tuning completed!")


if __name__ == "__main__":
    main()