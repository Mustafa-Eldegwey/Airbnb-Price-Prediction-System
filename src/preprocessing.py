import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, REGRESSION_TARGET
from src.features import ENGINEERED_NUMERIC_FEATURES, FeatureEngineer

REVIEWS_FEATURE = "reviews_per_month"
OTHER_NUMERIC_FEATURES = [
    feature for feature in NUMERICAL_FEATURES if feature != REVIEWS_FEATURE
] + ENGINEERED_NUMERIC_FEATURES


def build_preprocessor() -> Pipeline:
    reviews_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("scaler", StandardScaler()),
        ]
    )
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
            ("reviews", reviews_pipeline, [REVIEWS_FEATURE]),
            ("num", numeric_pipeline, OTHER_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("engineer", FeatureEngineer()), ("columns", columns)])


def remove_price_outliers(df: pd.DataFrame, z_threshold: float = 3.0) -> pd.DataFrame:
    price = df[REGRESSION_TARGET]
    z_scores = (price - price.mean()) / price.std()
    return df[z_scores.abs() <= z_threshold].reset_index(drop=True)