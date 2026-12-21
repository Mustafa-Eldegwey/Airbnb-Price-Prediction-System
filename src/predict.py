import joblib
from src.config import RESULTS_DIR
import pandas as pd
import json

from src.config import (
    REGRESSION_MODELS,
    CLASSIFICATION_MODELS,
    CLUSTERING_MODELS,
    CLASS_LABELS
)

from src.validation import validate_inputs


MODEL_REGISTRY = {
    "regression": REGRESSION_MODELS,
    "classification": CLASSIFICATION_MODELS,
    "clustering": CLUSTERING_MODELS
}


def get_available_models(task):

    if task not in MODEL_REGISTRY:
        raise ValueError("Unsupported machine learning task.")

    return [
        name
        for name, path in MODEL_REGISTRY[task].items()
        if path.exists()
    ]


def load_model(task, model_name):

    if task not in MODEL_REGISTRY:
        raise ValueError("Unsupported machine learning task.")

    if model_name not in MODEL_REGISTRY[task]:
        raise ValueError("Invalid model selection.")

    model_path = MODEL_REGISTRY[task][model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_name} is not available yet."
        )

    return joblib.load(model_path)


def predict_price(data, model_name):

    validated_data = validate_inputs(data)

    model = load_model("regression", model_name)

    predictions = model.predict(validated_data)

    return pd.DataFrame({
        "predicted_price": predictions
    })



def classify_price(data, model_name):

    validated_data = validate_inputs(data)

    model = load_model("classification", model_name)

    predictions_probabilities = model.predict_proba(validated_data)
    classes = list(model.classes_)

    above_budget_probabilities = predictions_probabilities[
        :, classes.index(1)
    ]

    metrics_path = (
        RESULTS_DIR / "classification" / "metrics.csv"
    )

    metrics = pd.read_csv(metrics_path)

    model_metrics = metrics[
        metrics["model"] == model_name
    ]

    if model_metrics.empty:
        raise ValueError(
            f"Threshold not found for {model_name}."
        )

    threshold = float(
        model_metrics.iloc[0]["selected_threshold"]
    )

    predictions = (
        above_budget_probabilities >= threshold
    ).astype(int)

    return pd.DataFrame({
        "predicted_class": predictions,
        "classification": [
            CLASS_LABELS[int(value)]
            for value in predictions
        ],
        "within_budget_probability": predictions_probabilities[
            :, classes.index(0)
        ],
        "above_budget_probability": above_budget_probabilities,
    })



def predict_cluster(data, model_name):

    validated_data = validate_inputs(data)

    model = load_model("clustering", model_name)

    clusters = model.predict(validated_data)

    filename = (
        "cluster_names_random.json"
        if model_name == "K-Means Random"
        else "cluster_names.json"
    )

    names_path = CLUSTERING_MODELS[model_name].parent / filename

    if not names_path.exists():
        names_path = RESULTS_DIR / "clustering" / filename

    cluster_names = {}

    if names_path.exists():
        with open(names_path, encoding="utf-8") as file:
            cluster_names = json.load(file)

    return pd.DataFrame({
        "cluster": clusters,
        "cluster_name": [
            cluster_names.get(
                str(cluster),
                f"Cluster {cluster} (Name unavailable)"
            )
            for cluster in clusters
        ]
    })