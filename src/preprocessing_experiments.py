import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    REGRESSION_TARGET,
    RESULTS_DIR,
)
from src.data import get_features, get_train_test

SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def save_result(result: pd.DataFrame, file_name: str) -> None:
    out_dir = RESULTS_DIR / "preprocessing"
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / file_name, index=False)


def load_train_with_missing() -> pd.DataFrame:
    train_df, _ = get_train_test()
    train_df = train_df.copy()
    train_df.loc[train_df["number_of_reviews"] == 0, "reviews_per_month"] = np.nan
    return train_df


def build_preprocessor(
    strategy: str = "median",
    fill_value=None,
    scaler: str = "standard",
    pca_components=None,
    numeric_features=None,
    categorical_features=None,
):
    numeric_features = numeric_features or NUMERICAL_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES
    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "none": "passthrough",
    }
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=strategy, fill_value=fill_value)),
            ("scaler", scalers[scaler]),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
    if pca_components is None:
        return columns
    return Pipeline(
        steps=[
            ("columns", columns),
            ("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)),
        ]
    )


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


def run_e01() -> pd.DataFrame:
    train_df = load_train_with_missing()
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


if __name__ == "__main__":
    print(run_e03())