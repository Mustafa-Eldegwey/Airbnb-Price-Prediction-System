
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    roc_auc_score,
    roc_curve,
    confusion_matrix,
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

    return float(thresholds[int(np.argmax(scores))])


def evaluate_model(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "specificity": specificity,
        "f1_score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def save_confusion_matrix(
    y_true,
    probabilities,
    threshold,
    model_name,
    mode,
    output_dir,
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_title(
        f"{model_name} - {mode} Confusion Matrix"
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Within Budget", "Above Budget"])
    ax.set_yticklabels(["Within Budget", "Above Budget"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="black",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    filename = f"{model_name.lower().replace(' ', '_')}_{mode.lower()}_confusion_matrix.png"

    fig.savefig(output_dir / filename, dpi=150)
    plt.close(fig)


def save_roc_curve(
    y_true,
    probabilities,
    model_name,
    output_dir,
):

    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_true,
        probabilities
    )

    auc = roc_auc_score(y_true, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"AUC = {auc:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_title(f"{model_name} ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    filename = f"{model_name.lower().replace(' ', '_')}_roc_curve.png"

    fig.savefig(output_dir / filename, dpi=150)
    plt.close(fig)

    return pd.DataFrame({
        "false_positive_rate": false_positive_rate,
        "true_positive_rate": true_positive_rate,
    })


def get_class_distribution(y, split_name):

    counts = y.value_counts().sort_index()

    return pd.DataFrame({
        "split": split_name,
        "class": counts.index,
        "class_name": [
            "Within Budget" if value == 0 else "Above Budget"
            for value in counts.index
        ],
        "count": counts.values,
        "percentage": (
            counts.values / len(y) * 100
        ),
    })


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

    results_dir = RESULTS_DIR / "classification"
    confusion_dir = results_dir / "confusion_matrices"
    roc_dir = results_dir / "roc_curves"

    results_dir.mkdir(parents=True, exist_ok=True)
    confusion_dir.mkdir(parents=True, exist_ok=True)
    roc_dir.mkdir(parents=True, exist_ok=True)

    models = get_classification_models()

    cv = StratifiedGroupKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []
    validation_predictions = []
    e06_results = []
    roc_data = []
    class_distributions = []

    class_distributions.append(
        get_class_distribution(y_train, "Training")
    )
    class_distributions.append(
        get_class_distribution(y_val, "Validation")
    )
    class_distributions.append(
        get_class_distribution(y_test, "Test")
    )

    for model_name, classifier in models.items():

        print(f"\nTraining {model_name}...")

        model = build_model_pipeline(classifier)

        cv_start = time.perf_counter()

        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            groups=groups_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1"],
            n_jobs=-1,
        )

        cv_time = time.perf_counter() - cv_start

        training_start = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - training_start

        classes = list(model.classes_)

        val_probabilities = model.predict_proba(X_val)[
            :, classes.index(1)
        ]

        best_threshold = find_best_threshold(
            y_val,
            val_probabilities,
        )

        inference_times = []

        for _ in range(5):
            inference_start = time.perf_counter()

            test_probabilities = model.predict_proba(X_test)[
                :, classes.index(1)
            ]

            inference_times.append(
                time.perf_counter() - inference_start
            )

        inference_time = float(np.mean(inference_times))

        model_path = CLASSIFICATION_MODELS[model_name]
        model_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, model_path)

        model_size_bytes = model_path.stat().st_size
        model_size_mb = model_size_bytes / (1024 * 1024)

        default_metrics = evaluate_model(
            y_test,
            test_probabilities,
            0.5,
        )

        tuned_metrics = evaluate_model(
            y_test,
            test_probabilities,
            best_threshold,
        )

        tuned_metrics.update({
            "model": model_name,
            "selected_threshold": best_threshold,
            "training_time_seconds": training_time,
            "cross_validation_time_seconds": cv_time,
            "inference_time_seconds": inference_time,
            "inference_time_ms_per_sample": (
                inference_time / len(X_test) * 1000
            ),
            "model_size_bytes": model_size_bytes,
            "model_size_mb": model_size_mb,
            "cv_accuracy_mean": cv_results[
                "test_accuracy"
            ].mean(),
            "cv_f1_mean": cv_results[
                "test_f1"
            ].mean(),
        })

        results.append(tuned_metrics)

        validation_predictions.append(
            pd.DataFrame({
                "model": model_name,
                "actual_label": y_val.to_numpy(),
                "above_budget_probability": val_probabilities,
            })
        )

        e06_results.append({
            "model": model_name,
            "mode": "Default",
            "threshold": 0.5,
            **default_metrics,
        })

        e06_results.append({
            "model": model_name,
            "mode": "Tuned",
            "threshold": best_threshold,
            **tuned_metrics,
        })

        save_confusion_matrix(
            y_test,
            test_probabilities,
            0.5,
            model_name,
            "Default",
            confusion_dir,
        )

        save_confusion_matrix(
            y_test,
            test_probabilities,
            best_threshold,
            model_name,
            "Tuned",
            confusion_dir,
        )

        model_roc_data = save_roc_curve(
            y_test,
            test_probabilities,
            model_name,
            roc_dir,
        )

        model_roc_data["model"] = model_name
        roc_data.append(model_roc_data)

        print(f"Selected threshold: {best_threshold:.2f}")
        print(f"Training time: {training_time:.4f} seconds")
        print(f"Inference time: {inference_time:.4f} seconds")
        print(f"Model size: {model_size_mb:.4f} MB")
        print(f"Tuned test metrics: {tuned_metrics}")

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

    pd.concat(
        class_distributions,
        ignore_index=True,
    ).to_csv(
        results_dir / "class_distribution.csv",
        index=False,
    )

    e06_df = pd.DataFrame(e06_results)

    e06_df.to_csv(
        results_dir / "E06_default_vs_tuned.csv",
        index=False,
    )

    pd.concat(
        roc_data,
        ignore_index=True,
    ).to_csv(
        roc_dir / "roc_curve_points.csv",
        index=False,
    )

    comparison_metrics = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "roc_auc",
    ]

    tree = results_df[
        results_df["model"] == "Decision Tree"
    ].iloc[0]

    adaboost = results_df[
        results_df["model"] == "AdaBoost"
    ].iloc[0]

    e07_rows = []

    for metric in comparison_metrics:
        e07_rows.append({
            "metric": metric,
            "decision_tree": tree[metric],
            "adaboost": adaboost[metric],
            "adaboost_minus_tree": (
                adaboost[metric] - tree[metric]
            ),
        })

    pd.DataFrame(e07_rows).to_csv(
        results_dir / "E07_decision_tree_vs_adaboost.csv",
        index=False,
    )

    print("\nAll classification models trained successfully.")
    print("\nFinal Results:")
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {results_dir}")


if __name__ == "__main__":
    train_classification_models()
