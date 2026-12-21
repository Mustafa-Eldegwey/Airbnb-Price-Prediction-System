import numpy as np
import pytest

from src.data import load_raw_data

from src.predict import (
    MODEL_REGISTRY,
    predict_price,
    classify_price,
    predict_cluster
)


PREDICTORS = {
    "regression": predict_price,
    "classification": classify_price,
    "clustering": predict_cluster
}

MODEL_CASES = [
    (task, model_name, path)
    for task, models in MODEL_REGISTRY.items()
    for model_name, path in models.items()
]


@pytest.mark.parametrize(
    "task,model_name,path",
    MODEL_CASES
)
def test_model_prediction(task, model_name, path):

    if not path.exists():

        pytest.skip("Model is not available yet.")

    data = load_raw_data().head(5)

    result = PREDICTORS[task](
        data,
        model_name
    )

    assert len(result) == len(data)

    if task == "regression":

        assert np.isfinite(
            result["predicted_price"]
        ).all()

    elif task == "classification":

        assert result["predicted_class"].isin(
            [0, 1]
        ).all()

        probabilities = (
            result["within_budget_probability"] +
            result["above_budget_probability"]
        )

        assert np.allclose(probabilities, 1.0)

    elif task == "clustering":

        assert result["cluster"].notna().all()