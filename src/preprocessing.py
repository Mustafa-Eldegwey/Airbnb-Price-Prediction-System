import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, REGRESSION_TARGET
from src.features import ENGINEERED_NUMERIC_FEATURES, FeatureEngineer


def build_preprocessor() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES + ENGINEERED_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("engineer", FeatureEngineer()), ("columns", columns)])


def remove_price_outliers(df: pd.DataFrame, z_threshold: float = 3.0) -> pd.DataFrame:
    price = df[REGRESSION_TARGET]
    z_scores = (price - price.mean()) / price.std()
    return df[z_scores.abs() <= z_threshold].reset_index(drop=True)