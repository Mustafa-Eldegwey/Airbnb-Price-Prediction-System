
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    cross_validate,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.config import (
    CLASSIFICATION_MODELS,
    CLASSIFICATION_TARGET,
    RANDOM_STATE,
    CV_FOLDS,
    RESULTS_DIR,
)

from src.data import get_train_test, get_features
from src.preprocessing import build_preprocessor


def get_classification_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "AdaBoost": AdaBoostClassifier(
            random_state=RANDOM_STATE
        ),
    }


def build_model_pipeline(classifier):
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def find_best_threshold(y_true, probabilities):
    thresholds = np.arange(0.10, 0.91, 0.01)

    scores = [
        f1_score(
            y_true,
            (probabilities >= threshold).astype(int),
            zero_division=0,
        )
        for threshold in thresholds
    ]

    best_index = int(np.argmax(scores))

    return float(thresholds[best_index])


def evaluate_model(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, predictions, zero_division=0
        ),
    }


def train_classification_models():
    train_df, test_df = get_train_test()

    X = get_features(train_df)
    y = train_df[CLASSIFICATION_TARGET]
    groups = train_df["host_id"]

    X_test = get_features(test_df)
    y_test = test_df[CLASSIFICATION_TARGET]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    groups_train = groups.iloc[train_idx]

    X_val = X.iloc[val_idx]
    y_val = y.iloc[val_idx]

    models = get_classification_models()

    cv = StratifiedGroupKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []
    validation_predictions = []

    for model_name, classifier in models.items():
        print(f"\nTraining {model_name}...")

        model = build_model_pipeline(classifier)

        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            groups=groups_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1"],
            n_jobs=-1,
        )

        model.fit(X_train, y_train)

        classes = list(model.classes_)

        val_probabilities = model.predict_proba(X_val)[
            :, classes.index(1)
        ]

        best_threshold = find_best_threshold(
            y_val,
            val_probabilities,
        )

        test_probabilities = model.predict_proba(X_test)[
            :, classes.index(1)
        ]

        metrics = evaluate_model(
            y_test,
            test_probabilities,
            best_threshold,
        )

        metrics.update({
            "model": model_name,
            "selected_threshold": best_threshold,
            "cv_accuracy_mean": cv_results[
                "test_accuracy"
            ].mean(),
            "cv_f1_mean": cv_results[
                "test_f1"
            ].mean(),
        })

        results.append(metrics)

        validation_predictions.append(
            pd.DataFrame({
                "model": model_name,
                "actual_label": y_val.to_numpy(),
                "above_budget_probability": val_probabilities,
            })
        )

        model_path = CLASSIFICATION_MODELS[model_name]
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)

        print(f"Selected threshold: {best_threshold:.2f}")
        print(f"Test metrics: {metrics}")
        print(f"Saved model to: {model_path}")

    results_dir = RESULTS_DIR / "classification"
    results_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        results_dir / "metrics.csv",
        index=False,
    )

    validation_df = pd.concat(
        validation_predictions,
        ignore_index=True,
    )

    validation_df.to_csv(
        results_dir / "validation_probabilities.csv",
        index=False,
    )

    print("\nAll classification models trained successfully.")
    print(f"Metrics saved to: {results_dir / 'metrics.csv'}")
    print(
        "Validation probabilities saved to: "
        f"{results_dir / 'validation_probabilities.csv'}"
    )
    print("\nFinal Results:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    train_classification_models()
