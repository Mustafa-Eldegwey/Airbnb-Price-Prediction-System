import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    BUDGET_LIMIT,
    CLASSIFICATION_TARGET,
    DATASET_PATH,
    FEATURES,
    RANDOM_STATE,
    REGRESSION_TARGET,
    TEST_SIZE,
)

DROP_COLUMNS = ["id", "name", "host_name", "last_review"]


def load_raw_data() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()
    df = df[df[REGRESSION_TARGET] > 0].copy()
    df = df.drop(columns=DROP_COLUMNS)
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    df[CLASSIFICATION_TARGET] = (df[REGRESSION_TARGET] > BUDGET_LIMIT).astype(int)
    return df.reset_index(drop=True)


def get_train_test():
    df = clean_data(load_raw_data())
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(splitter.split(df, groups=df["host_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


def get_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES]