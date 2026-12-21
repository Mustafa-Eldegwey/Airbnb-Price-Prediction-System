"""Regression track: data loading, the input contract, and the team's split rules.

Owner: Shahd Abdelaziz (branch ``feature/regression``).

This module belongs to the regression track, not to the shared preprocessing.
It exists because the shared ``src/data.py`` (Malak's file in the team plan)
does not exist yet, and the regression scripts need *something* to load the CSV
and apply the team's split rules. When the shared modules land, the regression
scripts switch with one flag and this file stops being used; nothing here is a
copy of, or a claim on, Malak's work.

The rules implemented here are not mine, they are the team's (team plan,
section 10 "قواعد مشتركة بين التيم قبل بداية التدريب"):

* one dataset and one cleaning rule set for everybody;
* ``random_state = 42`` as the base seed for every experiment;
* ~20% of the rows held out as an independent test set;
* the train/test split must respect ``host_id`` so listings that belong to the
  same host never sit on both sides (information leakage between a host's
  listings is a real effect in this dataset);
* 5-fold cross validation on the training data, also grouped by ``host_id``;
* the final model is chosen on validation (CV), never on the test set;
* preprocessing and model are saved together as one ``Pipeline``.

Everything below is data plumbing only. No model lives in this file.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# --------------------------------------------------------------------------
# Constants shared by every script in the regression track
# --------------------------------------------------------------------------
TARGET = "price"
GROUP_COL = "host_id"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

#: Input features used by the regression track so far. PROVISIONAL: Malak and
#: Mostafa own the final list, order and dtypes (team plan, section 10). When
#: they publish theirs, drop ``src/regression/team_contract.json`` in place and
#: these are ignored.
NUMERIC_FEATURES: List[str] = [
    "latitude",
    "longitude",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "days_since_last_review",  # derived from last_review, see base_clean()
    "has_reviews",             # derived from last_review, see base_clean()
]

CATEGORICAL_FEATURES: List[str] = [
    "neighbourhood_group",
    "neighbourhood",
    "room_type",
]

#: Columns that must never reach a model, with the reason each one is out.
EXCLUDED_AND_WHY: Dict[str, str] = {
    "id": "row identifier, no predictive meaning",
    "name": "free text; needs an NLP feature that is not in the shared contract",
    "host_id": "used only as the grouping key for the split, never as an input",
    "host_name": "free text / personal identifier",
    "last_review": "raw date; replaced by days_since_last_review",
    "price": "the target, and anything derived from it is a leakage ban",
}

TEAM_CONTRACT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "team_contract.json")


# --------------------------------------------------------------------------
# Loading and cleaning
# --------------------------------------------------------------------------
def load_raw(path: str) -> pd.DataFrame:
    """Read AB_NYC_2019.csv exactly as distributed."""
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"{path} has no '{TARGET}' column - wrong file?")
    return df


def base_clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Minimal, documented cleaning shared by the regression track.

    Deliberately conservative. Outlier treatment, imputation strategy,
    encoding and scaling are Malak's tasks; the team rule is that no outlier
    is deleted just because it is large. The only rows removed here are ones
    that cannot be true (a nightly price of zero or less) and duplicate ids.
    """
    report: Dict[str, object] = {}
    report["rows_raw"] = int(len(df))

    n_before = len(df)
    df = df.drop_duplicates(subset=["id"]).copy()
    report["duplicate_ids_dropped"] = int(n_before - len(df))

    n_before = len(df)
    df = df[df[TARGET] > 0].copy()
    report["non_positive_price_dropped"] = int(n_before - len(df))

    # last_review -> days since the newest review date in the file + a flag.
    # Never-reviewed listings keep NaN days (the imputer handles them) but get
    # has_reviews = 0, which is informative on its own.
    last_review = pd.to_datetime(df["last_review"], errors="coerce")
    reference_date = last_review.max()
    df["days_since_last_review"] = (reference_date - last_review).dt.days
    df["has_reviews"] = last_review.notna().astype(int)
    report["reference_date_for_days_since_review"] = str(reference_date.date())
    report["never_reviewed_rows"] = int(last_review.isna().sum())

    # Anything still missing in the inputs is left for the imputer on purpose.
    report["rows_clean"] = int(len(df))
    report["price_mean"] = round(float(df[TARGET].mean()), 2)
    report["price_median"] = round(float(df[TARGET].median()), 2)
    report["price_max"] = int(df[TARGET].max())
    return df, report


def load_feature_contract() -> Tuple[List[str], List[str], str]:
    """Return (numeric, categorical, source).

    If ``src/regression/team_contract.json`` exists it wins, because it means Malak and
    Mostafa published the shared input list. Otherwise the provisional lists
    at the top of this file are used.
    """
    if os.path.exists(TEAM_CONTRACT_PATH):
        with open(TEAM_CONTRACT_PATH, encoding="utf-8") as fh:
            cfg = json.load(fh)
        numeric = list(cfg["numeric"])
        categorical = list(cfg["categorical"])
        return numeric, categorical, f"team contract: {TEAM_CONTRACT_PATH}"
    return NUMERIC_FEATURES, CATEGORICAL_FEATURES, "regression-track provisional contract (pending Malak & Mostafa)"


def feature_frame(df: pd.DataFrame, numeric: List[str] | None = None,
                  categorical: List[str] | None = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned frame into X (only contract columns) and y."""
    if numeric is None or categorical is None:
        numeric, categorical, _ = load_feature_contract()
    features = numeric + categorical
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(
            "these contract features are not in the dataframe: "
            f"{missing}. Either the cleaning step changed or the contract is wrong."
        )
    leaked = [c for c in features if c in EXCLUDED_AND_WHY and c == TARGET]
    if leaked:
        raise ValueError(f"target used as an input: {leaked}")
    X = df[features].copy()
    y = df[TARGET].astype(float).copy()
    return X, y


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def group_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """20% grouped hold-out, seeded with RANDOM_STATE=42."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(df, groups=df[GROUP_COL]))
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    overlap = set(train[GROUP_COL]) & set(test[GROUP_COL])
    report = {
        "rows_train": int(len(train)),
        "rows_test": int(len(test)),
        "test_fraction": round(len(test) / len(df), 4),
        "hosts_train": int(train[GROUP_COL].nunique()),
        "hosts_test": int(test[GROUP_COL].nunique()),
        "host_overlap_between_train_and_test": len(overlap),
        "random_state": RANDOM_STATE,
    }
    if overlap:
        raise RuntimeError("grouped split leaked hosts across train/test")
    return train, test, report


# --------------------------------------------------------------------------
# Target transform helpers
# --------------------------------------------------------------------------
def target_transform(name: str):
    """Return (func, inverse_func) for the target.

    ``raw`` keeps dollars. ``log1p`` trains on log(1 + price), which tames the
    long right tail (median 106 $, max 10,000 $); predictions are mapped back
    to dollars before any metric is computed, so MAE/RMSE stay in dollars.
    """
    if name == "raw":
        return (lambda y: y), (lambda y: y)
    if name == "log1p":
        return np.log1p, np.expm1
    raise ValueError(f"unknown target transform: {name}")


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_fingerprint(path: str) -> Dict[str, object]:
    """Proof of which file every number in results/ came from."""
    df = load_raw(path)
    return {
        "path": path,
        "md5": file_md5(path),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "size_bytes": os.path.getsize(path),
    }
