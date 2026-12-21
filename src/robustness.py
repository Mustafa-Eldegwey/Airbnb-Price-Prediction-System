import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    CLASSIFICATION_MODELS,
    CLASSIFICATION_TARGET,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    REGRESSION_MODELS,
    REGRESSION_TARGET,
    RESULTS_DIR,
)
from src.data import get_features, get_train_test
from src.preprocessing import build_preprocessor

MISSING_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.25, 0.50]
N_REPEATS = 3


def inject_missing(X: pd.DataFrame, level: float, rng: np.random.Generator) -> pd.DataFrame:
    mask = rng.random(X.shape) < level
    return X.mask(mask)


def add_noise(
    X: pd.DataFrame, level: float, rng: np.random.Generator, scales: pd.Series
) -> pd.DataFrame:
    noisy = X.copy()
    for column in NUMERICAL_FEATURES:
        noisy[column] = X[column] + rng.normal(0, level * scales[column], len(X))
    return noisy


def perturb(X, kind, level, rng, scales):
    if kind == "Missing values":
        return inject_missing(X, level, rng)
    return add_noise(X, level, rng, scales)


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(model, X, y_true) -> dict:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def train_baseline_models(train_df: pd.DataFrame):
    X_train = get_features(train_df)
    regression = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
    }
    classification = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
    }
    regression_models = {}
    for name, estimator in regression.items():
        model = Pipeline(steps=[("prep", build_preprocessor()), ("model", estimator)])
        regression_models[name] = model.fit(X_train, train_df[REGRESSION_TARGET])
    classification_models = {}
    for name, estimator in classification.items():
        model = Pipeline(steps=[("prep", build_preprocessor()), ("model", estimator)])
        classification_models[name] = model.fit(X_train, train_df[CLASSIFICATION_TARGET])
    return regression_models, classification_models


def load_saved_models():
    regression_models = {
        name: joblib.load(path) for name, path in REGRESSION_MODELS.items() if path.exists()
    }
    classification_models = {
        name: joblib.load(path)
        for name, path in CLASSIFICATION_MODELS.items()
        if path.exists()
    }
    return regression_models, classification_models


def evaluate(models: dict, task: str, test_df: pd.DataFrame, scales: pd.Series) -> list:
    X_test = get_features(test_df)
    target = REGRESSION_TARGET if task == "regression" else CLASSIFICATION_TARGET
    y_test = test_df[target]
    rows = []
    for kind, levels in [("Missing values", MISSING_LEVELS), ("Noise", NOISE_LEVELS)]:
        for level in levels:
            repeats = 1 if level == 0 else N_REPEATS
            for model_name, model in models.items():
                scores = []
                for repeat in range(repeats):
                    rng = np.random.default_rng(RANDOM_STATE + repeat)
                    X_perturbed = perturb(X_test, kind, level, rng, scales)
                    if task == "regression":
                        scores.append(regression_metrics(y_test, model.predict(X_perturbed)))
                    else:
                        scores.append(classification_metrics(model, X_perturbed, y_test))
                averaged = pd.DataFrame(scores).mean().to_dict()
                rows.append(
                    {
                        "task": task,
                        "model": model_name,
                        "perturbation": kind,
                        "level": level,
                        **averaged,
                    }
                )
    return rows


def add_relative_change(result: pd.DataFrame) -> pd.DataFrame:
    main_metric = result["task"].map({"regression": "rmse", "classification": "f1"})
    result["main_metric"] = [
        row[metric] for (_, row), metric in zip(result.iterrows(), main_metric)
    ]
    reference = result[result["level"] == 0].groupby(["task", "model"])["main_metric"].first()
    result["main_metric_change_pct"] = [
        100 * (row["main_metric"] / reference[(row["task"], row["model"])] - 1)
        for _, row in result.iterrows()
    ]
    return result


def run_robustness(source: str = "baseline") -> pd.DataFrame:
    train_df, test_df = get_train_test()
    scales = get_features(train_df)[NUMERICAL_FEATURES].std()
    if source == "saved":
        regression_models, classification_models = load_saved_models()
    else:
        regression_models, classification_models = train_baseline_models(train_df)

    rows = []
    if regression_models:
        rows += evaluate(regression_models, "regression", test_df, scales)
    if classification_models:
        rows += evaluate(classification_models, "classification", test_df, scales)

    result = add_relative_change(pd.DataFrame(rows)).round(4)
    out_dir = RESULTS_DIR / "preprocessing"
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / f"robustness_{source}.csv", index=False)
    return result


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    result = run_robustness(source)
    columns = ["task", "model", "perturbation", "level", "main_metric", "main_metric_change_pct"]
    print(result[columns].to_string(index=False))