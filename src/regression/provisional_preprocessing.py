"""PROVISIONAL preprocessing owned by the regression track.

Malak owns the shared preprocessing (branch ``feature/preprocessing``,
tasks 1-9 in the team plan). This module is this track's own stand-in so the
regression work can run before hers lands. It is not a copy of her work and it
does not live at ``src/preprocessing.py`` - that path is hers. Swapping to the
real one is a single flag:

    python src/train_regression.py --preprocessor shared

which imports ``src.preprocessing.build_preprocessor`` (her file) instead of
this module. If her file is not there yet, the run stops with a clear message.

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


def resolve_preprocessor(kind: str = "provisional", numeric: List[str] | None = None,
                         categorical: List[str] | None = None, **kwargs):
    """Return the preprocessing step used by every regression pipeline.

    kind="provisional" -> this track's stand-in (default)
    kind="shared"      -> ``src/preprocessing.py``, Malak's file, which must
                          expose build_preprocessor(numeric, categorical, **kwargs)
    """
    from . import contract as contract_mod

    if numeric is None or categorical is None:
        numeric, categorical, _ = contract_mod.load_feature_contract()

    if kind == "provisional":
        return build_preprocessor(numeric, categorical, **kwargs)

    if kind == "shared":
        try:
            from src import preprocessing as shared  # type: ignore
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "shared preprocessing not found. Malak's module belongs at "
                "src/preprocessing.py and must expose "
                "build_preprocessor(numeric, categorical, **kwargs); "
                "then re-run with --preprocessor shared. "
                f"(original error: {exc})"
            ) from exc
        return shared.build_preprocessor(numeric, categorical, **kwargs)

    raise ValueError(f"unknown preprocessor kind: {kind}")
