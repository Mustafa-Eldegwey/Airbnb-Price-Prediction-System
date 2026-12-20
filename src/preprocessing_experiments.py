import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    NUMERICAL_FEATURES,
    REGRESSION_TARGET,
    RESULTS_DIR,
)
from src.data import get_features, get_train_test

SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def load_train_with_missing() -> pd.DataFrame:
    train_df, _ = get_train_test()
    train_df = train_df.copy()
    train_df.loc[train_df["number_of_reviews"] == 0, "reviews_per_month"] = np.nan
    return train_df


def build_preprocessor(strategy: str, fill_value=None) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=strategy, fill_value=fill_value)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def run_e01() -> pd.DataFrame:
    train_df = load_train_with_missing()
    X = get_features(train_df)
    y = train_df[REGRESSION_TARGET]
    groups = train_df["host_id"]
    cv = GroupKFold(n_splits=CV_FOLDS)

    options = {
        "Constant 0": ("constant", 0),
        "Median": ("median", None),
        "Mean": ("mean", None),
    }

    rows = []
    for name, (strategy, fill_value) in options.items():
        model = Pipeline(
            steps=[
                ("prep", build_preprocessor(strategy, fill_value)),
                ("model", LinearRegression()),
            ]
        )
        scores = cross_validate(
            model, X, y, groups=groups, cv=cv, scoring=SCORING
        )
        rows.append(
            {
                "method": name,
                "rmse": -scores["test_rmse"].mean(),
                "mae": -scores["test_mae"].mean(),
                "r2": scores["test_r2"].mean(),
            }
        )

    result = pd.DataFrame(rows).round(4)
    out_dir = RESULTS_DIR / "preprocessing"
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "E01_missing_values.csv", index=False)
    return result


if __name__ == "__main__":
    print(load_train_with_missing()["reviews_per_month"].isnull().sum())
    print(run_e01())