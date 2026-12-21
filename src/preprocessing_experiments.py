import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    REGRESSION_TARGET,
    RESULTS_DIR,
)
from src.data import get_features, get_train_test
from src.features import ENGINEERED_NUMERIC_FEATURES, FeatureEngineer

REVIEWS_FEATURE = "reviews_per_month"

SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def save_result(result: pd.DataFrame, file_name: str) -> None:
    out_dir = RESULTS_DIR / "preprocessing"
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / file_name, index=False)


def build_preprocessor(
    reviews_strategy: str = "constant",
    reviews_fill_value=0,
    scaler: str = "standard",
    encoding: str = "onehot",
    pca_components=None,
    categorical_features=None,
    engineer: bool = False,
    select_k=None,
):
    categorical_features = list(categorical_features or CATEGORICAL_FEATURES)
    other_numeric = [f for f in NUMERICAL_FEATURES if f != REVIEWS_FEATURE]
    if engineer:
        other_numeric = other_numeric + ENGINEERED_NUMERIC_FEATURES
    scalers = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "none": lambda: "passthrough",
    }
    reviews_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy=reviews_strategy, fill_value=reviews_fill_value),
            ),
            ("scaler", scalers[scaler]()),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scalers[scaler]()),
        ]
    )
    if encoding == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("reviews", reviews_pipeline, [REVIEWS_FEATURE]),
            ("num", numeric_pipeline, other_numeric),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
    steps = []
    if engineer:
        steps.append(("engineer", FeatureEngineer()))
    steps.append(("columns", columns))
    if select_k is not None:
        steps.append(("select", SelectKBest(f_regression, k=select_k)))
    if pca_components is not None:
        steps.append(
            ("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE))
        )
    if len(steps) == 1:
        return columns
    return Pipeline(steps=steps)


def cross_validate_model(model, train_df: pd.DataFrame) -> dict:
    scores = cross_validate(
        model,
        get_features(train_df),
        train_df[REGRESSION_TARGET],
        groups=train_df["host_id"],
        cv=GroupKFold(n_splits=CV_FOLDS),
        scoring=SCORING,
    )
    return {
        "rmse": -scores["test_rmse"].mean(),
        "mae": -scores["test_mae"].mean(),
        "r2": scores["test_r2"].mean(),
    }


def model_factories() -> dict:
    return {
        "Linear Regression": LinearRegression,
        "Decision Tree": lambda: DecisionTreeRegressor(
            max_depth=10, random_state=RANDOM_STATE
        ),
    }


def run_e01() -> pd.DataFrame:
    train_df, _ = get_train_test()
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
        rows.append({"method": name, **cross_validate_model(model, train_df)})
    result = pd.DataFrame(rows).round(4)
    save_result(result, "E01_missing_values.csv")
    return result


def iqr_bounds(values: pd.Series):
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def treat_outliers(train_part: pd.DataFrame, method: str) -> pd.DataFrame:
    price = train_part[REGRESSION_TARGET]
    if method == "Retain outliers":
        return train_part
    if method == "IQR remove":
        low, high = iqr_bounds(price)
        return train_part[(price >= low) & (price <= high)]
    if method == "Z-score remove":
        z_scores = (price - price.mean()) / price.std()
        return train_part[z_scores.abs() <= 3]
    if method == "IQR cap":
        low, high = iqr_bounds(price)
        capped = train_part.copy()
        capped[REGRESSION_TARGET] = price.clip(lower=low, upper=high)
        return capped
    raise ValueError(method)


def run_e02() -> pd.DataFrame:
    train_df, _ = get_train_test()
    groups = train_df["host_id"]
    cv = GroupKFold(n_splits=CV_FOLDS)
    methods = ["Retain outliers", "IQR remove", "Z-score remove", "IQR cap"]

    rows = []
    for method in methods:
        rmse_list, mae_list, r2_list, removed_list = [], [], [], []
        for fit_idx, val_idx in cv.split(train_df, groups=groups):
            fit_part = train_df.iloc[fit_idx]
            val_part = train_df.iloc[val_idx]
            treated = treat_outliers(fit_part, method)

            model = Pipeline(
                steps=[
                    ("prep", build_preprocessor()),
                    ("model", LinearRegression()),
                ]
            )
            model.fit(get_features(treated), treated[REGRESSION_TARGET])
            predictions = model.predict(get_features(val_part))
            actual = val_part[REGRESSION_TARGET]

            rmse_list.append(np.sqrt(mean_squared_error(actual, predictions)))
            mae_list.append(mean_absolute_error(actual, predictions))
            r2_list.append(r2_score(actual, predictions))
            removed_list.append(len(fit_part) - len(treated))

        rows.append(
            {
                "method": method,
                "rows_removed_per_fold": np.mean(removed_list),
                "rmse": np.mean(rmse_list),
                "mae": np.mean(mae_list),
                "r2": np.mean(r2_list),
            }
        )

    result = pd.DataFrame(rows).round(4)
    save_result(result, "E02_outliers.csv")
    return result


def run_e03() -> pd.DataFrame:
    train_df, _ = get_train_test()
    scalers = {
        "No scaling": "none",
        "Standardization": "standard",
        "Min-Max": "minmax",
    }
    models = {
        "Linear Regression": LinearRegression,
        "Ridge": lambda: Ridge(alpha=1.0),
        "KNN": lambda: KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
    }
    rows = []
    for model_name, make_model in models.items():
        for scaler_name, scaler in scalers.items():
            model = Pipeline(
                steps=[
                    ("prep", build_preprocessor(scaler=scaler)),
                    ("model", make_model()),
                ]
            )
            rows.append(
                {
                    "model": model_name,
                    "scaling": scaler_name,
                    **cross_validate_model(model, train_df),
                }
            )
    result = pd.DataFrame(rows).round(4)
    save_result(result, "E03_scaling.csv")
    return result


def run_e04() -> pd.DataFrame:
    train_df, _ = get_train_test()
    variants = {
        "Original (10 features)": {},
        "Original + engineered (14 features)": {"engineer": True},
        "Engineered, without neighbourhood": {
            "engineer": True,
            "categorical_features": ["neighbourhood_group", "room_type"],
        },
        "Engineered + SelectKBest (k=50)": {"engineer": True, "select_k": 50},
    }
    rows = []
    for model_name, make_model in model_factories().items():
        for variant_name, options in variants.items():
            model = Pipeline(
                steps=[
                    ("prep", build_preprocessor(**options)),
                    ("model", make_model()),
                ]
            )
            rows.append(
                {
                    "model": model_name,
                    "features": variant_name,
                    **cross_validate_model(model, train_df),
                }
            )
    result = pd.DataFrame(rows).round(4)
    save_result(result, "E04_feature_engineering.csv")
    return result


def run_e05() -> pd.DataFrame:
    train_df, _ = get_train_test()
    variants = {
        "Without PCA": None,
        "PCA (95% variance)": 0.95,
        "PCA (50 components)": 50,
        "PCA (20 components)": 20,
    }
    rows = []
    for model_name, make_model in model_factories().items():
        for variant_name, components in variants.items():
            prep = build_preprocessor(pca_components=components)
            n_features = prep.fit_transform(get_features(train_df)).shape[1]
            model = Pipeline(steps=[("prep", prep), ("model", make_model())])
            rows.append(
                {
                    "model": model_name,
                    "setup": variant_name,
                    "n_features": n_features,
                    **cross_validate_model(model, train_df),
                }
            )
    result = pd.DataFrame(rows).round(4)
    save_result(result, "E05_pca.csv")
    return result


def run_encoding() -> pd.DataFrame:
    train_df, _ = get_train_test()
    encodings = {"One-Hot Encoding": "onehot", "Ordinal Encoding": "ordinal"}
    rows = []
    for model_name, make_model in model_factories().items():
        for encoding_name, encoding in encodings.items():
            prep = build_preprocessor(encoding=encoding)
            n_features = prep.fit_transform(get_features(train_df)).shape[1]
            model = Pipeline(steps=[("prep", prep), ("model", make_model())])
            rows.append(
                {
                    "model": model_name,
                    "encoding": encoding_name,
                    "n_features": n_features,
                    **cross_validate_model(model, train_df),
                }
            )
    result = pd.DataFrame(rows).round(4)
    save_result(result, "encoding_comparison.csv")
    return result


if __name__ == "__main__":
    runners = {
        "e01": run_e01,
        "e02": run_e02,
        "e03": run_e03,
        "e04": run_e04,
        "e05": run_e05,
        "encoding": run_encoding,
    }
    for name in sys.argv[1:] or list(runners):
        print(name.upper())
        print(runners[name.lower()]())