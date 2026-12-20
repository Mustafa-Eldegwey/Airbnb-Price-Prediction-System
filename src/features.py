import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CENTER_LATITUDE = 40.7580
CENTER_LONGITUDE = -73.9855
EARTH_RADIUS_KM = 6371.0

ENGINEERED_NUMERIC_FEATURES = [
    "distance_to_center_km",
    "is_long_stay",
    "has_reviews",
    "is_multi_listing_host",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    lat = np.radians(df["latitude"])
    lon = np.radians(df["longitude"])
    center_lat = np.radians(CENTER_LATITUDE)
    center_lon = np.radians(CENTER_LONGITUDE)
    a = (
        np.sin((lat - center_lat) / 2) ** 2
        + np.cos(lat) * np.cos(center_lat) * np.sin((lon - center_lon) / 2) ** 2
    )
    df["distance_to_center_km"] = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    df["is_long_stay"] = (df["minimum_nights"] >= 30).astype(int)
    df["has_reviews"] = (df["number_of_reviews"] > 0).astype(int)
    df["is_multi_listing_host"] = (df["calculated_host_listings_count"] > 1).astype(int)
    return df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return add_engineered_features(X)