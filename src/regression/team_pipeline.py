"""Adapter between the regression track and the team's shared pipeline.

The regression track was written before the shared pipeline existed, against
``src/regression/provisional_preprocessing.py``. The shared pipeline is in the
repository now:

* ``src/data.py``          - load, clean, grouped 20% split, feature selection
* ``src/features.py``      - the four engineered numeric features
* ``src/preprocessing.py`` - the shared ColumnTransformer (imputers, scalers,
                             one-hot encoder) wrapped in one sklearn Pipeline
* ``src/config.py``        - shared feature lists, seed, test size, paths

This module is the only place the regression scripts touch those files, and it
does not modify them: ``build_preprocessor()`` is called exactly the way the
classification and clustering tracks call it, with no arguments.

What changes for the regression models when the shared pipeline is used (the
team's rules win, so these are not bugs):

* the input frame is ``src.config.FEATURES`` - the same 10 columns the app
  sends through ``src/validation.py``;
* ``days_since_last_review`` and the ``last_review``-based ``has_reviews`` are
  gone, because the shared cleaning drops ``last_review``;
* the shared preprocessing adds four engineered features instead
  (``src/features.py``): ``distance_to_center_km``, ``is_long_stay``,
  ``has_reviews`` (from ``number_of_reviews``), ``is_multi_listing_host``;
* the 20% hold-out and the seed come from ``src.data.get_train_test()``, the
  same split the classification and clustering tracks use.

What does not change: the target (``price``), the grouped-by-``host_id`` split,
the 5-fold ``GroupKFold`` on the training data, and the rule that the model is
chosen on validation and never on the test set.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import pandas as pd

# The repository root has to be importable when a script is run as
# ``python src/train_regression.py``.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    FEATURES,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    REGRESSION_TARGET,
    TEST_SIZE,
)
from src.data import DROP_COLUMNS, clean_data, get_features, get_train_test, load_raw_data  # noqa: E402
from src.features import ENGINEERED_NUMERIC_FEATURES  # noqa: E402
from src.preprocessing import build_preprocessor as _team_build_preprocessor  # noqa: E402

TARGET = REGRESSION_TARGET
GROUP_COL = "host_id"


def available() -> bool:
    """True when every shared module the regression track needs is present."""
    try:
        import src.data  # noqa: F401
        import src.features  # noqa: F401
        import src.preprocessing  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def require_available() -> None:
    if not available():
        raise SystemExit(
            "the shared pipeline is not complete in this checkout: src/data.py, "
            "src/features.py and src/preprocessing.py must all exist. "
            "Run with --preprocessor provisional to use the regression track's "
            "own stand-in instead."
        )


def feature_lists() -> Tuple[List[str], List[str], str]:
    """The team's input contract: (numeric, categorical, source)."""
    return (
        list(NUMERICAL_FEATURES),
        list(CATEGORICAL_FEATURES),
        "src/config.py (team shared feature list)",
    )


def build_preprocessor():
    """The team's shared preprocessing, called exactly as the other tracks call it.

    ``src.preprocessing.build_preprocessor()`` takes no arguments on purpose:
    the shared module owns the imputation, scaling, encoding and feature
    engineering. The regression track therefore cannot pass its old
    ``scale=``/``use_pca=`` switches through it; those only exist in the
    provisional stand-in and are used by the preprocessing experiments.
    """
    require_available()
    return _team_build_preprocessor()


def input_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The model input: exactly ``src.config.FEATURES``, in the team's order."""
    return get_features(df)


def target_series(df: pd.DataFrame) -> pd.Series:
    return df[TARGET].astype(float)


def cleaning_accounting(raw: pd.DataFrame) -> Dict[str, object]:
    """Count every row the shared cleaning removes, using its own steps.

    ``src.data.clean_data`` does not report what it dropped, so the steps are
    replayed here one by one to attribute the rows. The replay is checked
    against ``clean_data`` itself before the numbers are used.
    """
    n_raw = int(len(raw))

    deduped = raw.drop_duplicates()
    n_duplicates = n_raw - int(len(deduped))

    positive = deduped[deduped[TARGET] > 0]
    n_non_positive = int(len(deduped)) - int(len(positive))

    team_clean = clean_data(raw)
    if len(team_clean) != len(positive):
        raise RuntimeError(
            "the row replay does not match src.data.clean_data: "
            f"{len(positive)} vs {len(team_clean)} rows. The shared cleaning "
            "changed - update cleaning_accounting() before trusting the audit."
        )

    return {
        "rows_raw": n_raw,
        "duplicate_rows_dropped": n_duplicates,
        "non_positive_price_dropped": n_non_positive,
        "rows_clean": int(len(team_clean)),
        "columns_dropped": list(DROP_COLUMNS),
        "column_added": "price_category (price > 150, the classification target; never a regression input)",
        "target": TARGET,
        "price_mean": round(float(team_clean[TARGET].mean()), 2),
        "price_median": round(float(team_clean[TARGET].median()), 2),
        "price_max": int(team_clean[TARGET].max()),
    }


def load_data() -> Dict[str, object]:
    """Everything the regression scripts need, from the shared modules only.

    Returns train/test frames (the team's grouped 20% split), the row
    accounting, the split report and the feature contract.
    """
    require_available()

    raw = load_raw_data()
    accounting = cleaning_accounting(raw)
    train_df, test_df = get_train_test()

    overlap = set(train_df[GROUP_COL]) & set(test_df[GROUP_COL])
    if overlap:
        raise RuntimeError(f"the shared split leaked {len(overlap)} hosts across train/test")

    numeric, categorical, contract_source = feature_lists()
    split_report = {
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "test_fraction": round(len(test_df) / (len(train_df) + len(test_df)), 4),
        "hosts_train": int(train_df[GROUP_COL].nunique()),
        "hosts_test": int(test_df[GROUP_COL].nunique()),
        "host_overlap_between_train_and_test": len(overlap),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "splitter": "sklearn.model_selection.GroupShuffleSplit on host_id (src/data.get_train_test)",
    }

    return {
        "train_df": train_df,
        "test_df": test_df,
        "cleaning": accounting,
        "split": split_report,
        "feature_contract": {
            "numeric": numeric,
            "categorical": categorical,
            "source": contract_source,
            "engineered_numeric": list(ENGINEERED_NUMERIC_FEATURES),
            "engineered_in": "src/features.py, added inside the shared preprocessing pipeline",
            "input_columns": list(FEATURES),
        },
        "dataset_path": str(DATASET_PATH),
    }
