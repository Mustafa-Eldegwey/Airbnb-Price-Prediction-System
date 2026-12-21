import numpy as np
import pandas as pd

from src.config import (
    FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)

NUMERICAL_LIMITS = {
    "latitude": (-90, 90),
    "longitude": (-180, 180),
    "minimum_nights": (1, None),
    "number_of_reviews": (0, None),
    "reviews_per_month": (0, None),
    "calculated_host_listings_count": (1, None),
    "availability_365": (0, 365)
}

INTEGER_FEATURES = [
    "minimum_nights",
    "number_of_reviews",
    "calculated_host_listings_count",
    "availability_365"
]


def validate_inputs(data):

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("No records were provided.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")

    missing_columns = [
        feature for feature in FEATURES
        if feature not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {', '.join(missing_columns)}"
        )

    validated_data = data[FEATURES].copy()

    for feature in CATEGORICAL_FEATURES:

        values = (
            validated_data[feature]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

        validated_data[feature] = (
            values.astype(object)
            .where(values.notna(), np.nan)
        )

    for feature in NUMERICAL_FEATURES:

        original = validated_data[feature].replace(
            r"^\s*$",
            np.nan,
            regex=True
        )

        converted = pd.to_numeric(
            original,
            errors="coerce"
        ).astype(float)

        invalid = original.notna() & (
            converted.isna() | np.isinf(converted)
        )

        if invalid.any():
            raise ValueError(
                f"{feature} must contain valid numerical values."
            )

        minimum, maximum = NUMERICAL_LIMITS[feature]

        if minimum is not None:
            if (converted.dropna() < minimum).any():
                raise ValueError(
                    f"{feature} must be at least {minimum}."
                )

        if maximum is not None:
            if (converted.dropna() > maximum).any():
                raise ValueError(
                    f"{feature} must not exceed {maximum}."
                )

        if feature in INTEGER_FEATURES:
            if (converted.dropna() % 1 != 0).any():
                raise ValueError(
                    f"{feature} must contain whole numbers."
                )

        validated_data[feature] = converted

    return validated_data