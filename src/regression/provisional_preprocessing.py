"""PROVISIONAL preprocessing owned by the regression track.

The shared preprocessing now exists at ``src/preprocessing.py`` (Malak's file,
built on ``src/features.py`` and ``src/config.py``). It is the default for every
regression script:

    python src/train_regression.py                 # team pipeline (default)
    python src/train_regression.py --preprocessor provisional   # this stand-in

The switch lives in ``resolve_preprocessor`` below, and the team pipeline is
reached through ``src/regression/team_pipeline.py``. This module stays in the
repository for one reason: its ``scale`` / ``use_pca`` switches are what the
preprocessing experiments (E01-E05) run the regression models through, and the
shared ``build_preprocessor()`` deliberately takes no arguments. Nothing here
is a copy of, or a claim on, Malak's work.

What this stand-in does (nothing more):

* numeric columns -> median imputation -> optional StandardScaler / MinMaxScaler
* categorical columns -> most-frequent imputation -> OneHotEncoder(handle_unknown="ignore")
  (``handle_unknown="ignore"`` is what keeps the app from crashing on an
  unseen neighbourhood at prediction time)
* everything is fit inside the Pipeline, so it is fit on training folds only.

Not done here, because it is Malak's job: outlier treatment, missing-value
strategy comparison, target encoding, engineered features, feature selection
and PCA. ``build_preprocessor`` exposes switches (``scale``, ``use_pca``) so
her variants can be run through the regression models for experiments E01-E05.
"""

from __future__ import annotations

from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


def build_preprocessor(numeric: List[str], categorical: List[str],
                       scale: str = "standard", use_pca: bool = False,
                       pca_variance: float = 0.95) -> ColumnTransformer:
    """One ColumnTransformer = the whole provisional preprocessing contract.

    scale: "standard" | "minmax" | "none"
    use_pca: wrap the transform in a PCA step (experiment E05 only)
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scale == "minmax":
        num_steps.append(("scaler", MinMaxScaler()))
    elif scale != "none":
        raise ValueError(f"unknown scale mode: {scale}")

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    if use_pca:
        return Pipeline(
            [
                ("prep", pre),
                ("pca", PCA(n_components=pca_variance, random_state=42)),
            ]
        )
    return pre


def resolve_preprocessor(kind: str = "team", numeric: List[str] | None = None,
                         categorical: List[str] | None = None, **kwargs):
    """Return the preprocessing step used by every regression pipeline.

    kind="team"        -> ``src/preprocessing.build_preprocessor()``, the shared
                          pipeline. It takes no arguments: the shared module owns
                          imputation, scaling, encoding and feature engineering.
    kind="shared"      -> alias for "team", kept because the scripts used to say
                          ``--preprocessor shared``.
    kind="provisional" -> this track's stand-in, with the ``scale`` / ``use_pca``
                          switches. Used by the preprocessing experiments only.
    """
    from . import contract as contract_mod

    if kind in ("team", "shared"):
        from . import team_pipeline

        if kwargs:
            raise ValueError(
                "the team's build_preprocessor() takes no arguments; these "
                f"switches only exist in the provisional stand-in: {sorted(kwargs)}. "
                "Run with --preprocessor provisional for those experiments."
            )
        return team_pipeline.build_preprocessor()

    if kind == "provisional":
        if numeric is None or categorical is None:
            numeric, categorical, _ = contract_mod.load_feature_contract()
        return build_preprocessor(numeric, categorical, **kwargs)

    raise ValueError(f"unknown preprocessor kind: {kind}")
