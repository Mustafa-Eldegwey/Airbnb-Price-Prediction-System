import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES

from src.validation import validate_inputs


@pytest.fixture
def valid_data():

    return pd.DataFrame([{
        "neighbourhood_group": "Brooklyn",
        "neighbourhood": "South Slope",
        "room_type": "Private room",
        "latitude": 40.66491,
        "longitude": -73.98578,
        "minimum_nights": 2,
        "number_of_reviews": 10,
        "reviews_per_month": 2.5,
        "calculated_host_listings_count": 1,
        "availability_365": 180
    }])


def test_valid_input(valid_data):

    result = validate_inputs(valid_data)

    assert list(result.columns) == FEATURES
    assert len(result) == 1


def test_missing_values(valid_data):

    valid_data.loc[0, "reviews_per_month"] = np.nan

    result = validate_inputs(valid_data)

    assert pd.isna(result.loc[0, "reviews_per_month"])


def test_unknown_category(valid_data):

    valid_data.loc[0, "neighbourhood"] = "Unknown Area"

    result = validate_inputs(valid_data)

    assert result.loc[0, "neighbourhood"] == "Unknown Area"


def test_missing_column(valid_data):

    data = valid_data.drop(columns=["latitude"])

    with pytest.raises(ValueError):

        validate_inputs(data)


def test_reordered_columns(valid_data):

    data = valid_data[FEATURES[::-1]]

    result = validate_inputs(data)

    assert list(result.columns) == FEATURES


def test_extra_columns(valid_data):

    valid_data["extra_column"] = "example"

    result = validate_inputs(valid_data)

    assert "extra_column" not in result.columns


def test_invalid_number(valid_data):

    valid_data["latitude"] = "invalid"

    with pytest.raises(ValueError):

        validate_inputs(valid_data)


@pytest.mark.parametrize(
    "column,value",
    [
        ("number_of_reviews", -10),
        ("availability_365", 500),
        ("minimum_nights", 0),
        ("latitude", 100),
        ("longitude", -200),
        ("calculated_host_listings_count", 0),
        ("reviews_per_month", -5),
        ("minimum_nights", 2.5)
    ]
)
def test_invalid_ranges(valid_data, column, value):

    valid_data[column] = float(value)

    with pytest.raises(ValueError):

        validate_inputs(valid_data)


def test_empty_dataset():

    data = pd.DataFrame(columns=FEATURES)

    with pytest.raises(ValueError):

        validate_inputs(data)


def test_duplicate_columns(valid_data):

    data = pd.concat(
        [valid_data, valid_data[["latitude"]]],
        axis=1
    )

    with pytest.raises(ValueError):

        validate_inputs(data)