"""Train, tune, evaluate and save Shahd's three regression models.

Tasks covered (team plan, section 04 "Shahd Abdelaziz"):
  Task 1  LinearRegression, DecisionTreeRegressor, AdaBoostRegressor
  Task 2  linear regression: fit, error analysis, actual vs predicted, residuals
  Task 3  decision tree: several max_depth values, overfitting, pruning
  Task 4  adaboost: several n_estimators and learning_rate values, vs the tree
  Task 5  MAE, MSE, RMSE, R2, training time, inference time, model size
  Task 6  5-fold (grouped) CV, GridSearchCV / RandomizedSearchCV, default vs tuned
  Task 7  the figures are produced here and in regression_experiments.py
  Task 8  models saved with joblib together with their preprocessing
  Bonus   automatic model selection on validation RMSE (never on the test set)

Preprocessing: by default the three models are trained on the team's shared
pipeline (``src/data.py`` for loading, cleaning and the grouped split,
``src/preprocessing.py`` for imputation, scaling, encoding and the engineered
features). The regression track's own provisional stand-in is still reachable
with ``--preprocessor provisional``, for comparison only.

Run from the repository root:

    python src/train_regression.py

Everything it prints is also written to results/regression/ so the numbers in
the report can be traced back to a file.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor, plot_tree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.regression import contract as D  # noqa: E402
from src.regression import team_pipeline as T  # noqa: E402
from src.regression.provisional_preprocessing import resolve_preprocessor  # noqa: E402

MODEL_NAMES = ["linear_regression", "decision_tree", "adaboost"]
DISPLAY = {
    "linear_regression": "Linear Regression",
    "decision_tree": "Decision Tree",
    "adaboost": "AdaBoost",
}
COLORS = {"linear_regression": "#1f77b4", "decision_tree": "#d62728", "adaboost": "#2ca02c"}


# --------------------------------------------------------------------------
# Metrics and timing
# --------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """The metrics the brief asks for, all in dollars where they are dollars."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(y_true, y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_pct_extra": float(mape),
    }


def model_size_kb(pipeline) -> float:
    """Uncompressed joblib footprint = what the app has to load in memory."""
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "model.joblib")
        joblib.dump(pipeline, path, compress=0)
        return os.path.getsize(path) / 1024.0


def timed_predict(pipeline, X, repeats: int = 3) -> Tuple[float, np.ndarray]:
    times = []
    preds = None
    for _ in range(repeats):
        start = time.perf_counter()
        preds = pipeline.predict(X)
        times.append(time.perf_counter() - start)
    return float(np.median(times)), preds


def build_pipeline(regressor, preprocessor, target_transform: str) -> Pipeline:
    func, inverse = D.target_transform(target_transform)
    wrapped = TransformedTargetRegressor(regressor=regressor, func=func, inverse_func=inverse)
    return Pipeline([("preprocess", preprocessor), ("model", wrapped)])


def make_preprocessor(args, numeric=None, categorical=None):
    """The preprocessing step for this run.

    team / shared -> the shared pipeline from ``src/preprocessing.py``. It takes
    no arguments, so the ``--scale`` switch does not apply to it.
    provisional   -> this track's stand-in, with the scale/PCA switches.
    """
    if args.preprocessor in ("team", "shared"):
        return resolve_preprocessor("team")
    return resolve_preprocessor("provisional", numeric, categorical, scale=args.scale)


def fresh_model(name: str):
    if name == "linear_regression":
        return LinearRegression()
    if name == "decision_tree":
        return DecisionTreeRegressor(random_state=D.RANDOM_STATE)
    if name == "adaboost":
        return AdaBoostRegressor(random_state=D.RANDOM_STATE)
    raise ValueError(name)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _style():
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 130,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def fig_actual_vs_predicted(preds: Dict[str, np.ndarray], y_true: np.ndarray, path: str):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1))
    limit = float(np.percentile(y_true, 99.5))
    for ax, name in zip(axes, MODEL_NAMES):
        y_pred = preds[name]
        ax.scatter(y_true, y_pred, s=5, alpha=0.25, color=COLORS[name], linewidths=0)
        ax.plot([0, limit], [0, limit], "k--", linewidth=1, label="perfect prediction")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        ax.set_title(f"{DISPLAY[name]}\nRMSE = ${rmse:,.0f}")
        ax.set_xlabel("actual price ($)")
        ax.set_ylabel("predicted price ($)")
    axes[0].legend(loc="upper left", fontsize=7, frameon=False)
    fig.suptitle("Actual vs predicted price - test set (axes clipped at the 99.5th percentile)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_residuals(preds: Dict[str, np.ndarray], y_true: np.ndarray, path: str, hist_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1))
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, ax2, name in zip(axes, axes2, MODEL_NAMES):
        residual = y_true - preds[name]
        ax.scatter(preds[name], residual, s=5, alpha=0.25, color=COLORS[name], linewidths=0)
        ax.axhline(0, color="k", linewidth=1)
        ax.set_xlim(0, float(np.percentile(preds[name], 99.5)))
        ax.set_title(DISPLAY[name])
        ax.set_xlabel("predicted price ($)")
        ax.set_ylabel("residual = actual - predicted ($)")
        ax2.hist(np.clip(residual, -300, 300), bins=60, color=COLORS[name], alpha=0.85)
        ax2.set_title(f"{DISPLAY[name]}\nmean residual = ${residual.mean():,.1f}")
        ax2.set_xlabel("residual ($, clipped to +/-300)")
        ax2.set_ylabel("count")
    fig.suptitle("Residual analysis - a good model shows a cloud around zero, no funnel shape")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig2.suptitle("Residual distribution - the long right tail is underpriced expensive listings")
    fig2.tight_layout()
    fig2.savefig(hist_path, bbox_inches="tight")
    plt.close(fig)
    plt.close(fig2)


def fig_metrics_comparison(df: pd.DataFrame, path: str):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    labels = [DISPLAY[m] for m in df["model"]]
    x = np.arange(len(labels))
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        values = df[metric].values
        bars = ax.bar(x, values, color=[COLORS[m] for m in df["model"]])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_title(metric)
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:,.3f}" if metric == "R2" else f"{value:,.0f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=7,
            )
    fig.suptitle("Regression metrics comparison - tuned models, same test set")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_timing_size(df: pd.DataFrame, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    labels = [DISPLAY[m] for m in df["model"]]
    x = np.arange(len(labels))
    axes[0].bar(x, df["training_time_s"], color=[COLORS[m] for m in df["model"]])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("seconds")
    axes[0].set_title("Training time")
    axes[1].bar(x, df["model_size_kb"] / 1024.0, color=[COLORS[m] for m in df["model"]])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right")
    axes[1].set_ylabel("MB")
    axes[1].set_title("Model size (joblib, uncompressed)")
    fig.suptitle("Cost of each model - accuracy is not the only column the report needs")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_tree(pipeline: Pipeline, path: str, max_depth: int = 3):
    """Draw the top of the tuned decision tree."""
    prep = pipeline.named_steps["preprocess"]
    regressor = pipeline.named_steps["model"].regressor_
    if not hasattr(regressor, "tree_"):
        return False
    try:
        names = list(prep.get_feature_names_out())
    except Exception:
        # The shared pipeline's FeatureEngineer does not implement
        # get_feature_names_out, so ask the column transformer directly: it sits
        # after the engineer step and names every column the tree sees.
        try:
            names = list(prep.named_steps["columns"].get_feature_names_out())
        except Exception:
            names = None
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        regressor,
        max_depth=max_depth,
        feature_names=names,
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        fontsize=6,
        ax=ax,
    )
    ax.set_title(
        f"Tuned Decision Tree - top {max_depth} levels "
        f"(max_depth={regressor.get_params().get('max_depth')}, "
        f"ccp_alpha={regressor.get_params().get('ccp_alpha')})"
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------
def evaluate(name: str, pipeline: Pipeline, X_train, y_train, X_test, y_test) -> Dict[str, object]:
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = time.perf_counter() - start

    infer_time, y_pred = timed_predict(pipeline, X_test)
    metrics = regression_metrics(y_test.values, y_pred)
    metrics.update(
        {
            "model": name,
            "training_time_s": round(fit_time, 3),
            "inference_time_total_s": round(infer_time, 4),
            "inference_time_per_1k_rows_ms": round(infer_time / len(X_test) * 1000 * 1000, 2),
            "model_size_kb": round(model_size_kb(pipeline), 1),
        }
    )
    return metrics


def grouped_cv_rmse(pipeline: Pipeline, X, y, groups, folds: int, n_jobs: int) -> Tuple[float, float]:
    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=GroupKFold(n_splits=folds),
        groups=groups,
        scoring="neg_root_mean_squared_error",
        n_jobs=n_jobs,
    )
    rmse = -scores
    return float(rmse.mean()), float(rmse.std())


# --------------------------------------------------------------------------
# Tuning
# --------------------------------------------------------------------------
def tune_decision_tree(X_train, y_train, groups, preprocessor, target_transform,
                       folds: int, n_jobs: int, quick: bool) -> Tuple[Dict[str, object], object]:
    depths = [4, 8] if quick else [4, 6, 8, 10, 12, 16, None]
    leaves = [5] if quick else [1, 5, 20]
    grid = {
        "model__regressor__max_depth": depths,
        "model__regressor__min_samples_leaf": leaves,
    }
    search = GridSearchCV(
        build_pipeline(DecisionTreeRegressor(random_state=D.RANDOM_STATE), preprocessor, target_transform),
        grid,
        cv=GroupKFold(n_splits=folds),
        scoring="neg_root_mean_squared_error",
        n_jobs=n_jobs,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train, groups=groups)
    return search.best_params_, search


def tune_adaboost(X_train, y_train, groups, preprocessor, target_transform,
                  folds: int, n_jobs: int, n_iter: int, quick: bool) -> Tuple[Dict[str, object], object]:
    if quick:
        space = {"model__regressor__n_estimators": [50, 150], "model__regressor__learning_rate": [0.1, 1.0]}
    else:
        space = {
            "model__regressor__n_estimators": [50, 100, 200],
            "model__regressor__learning_rate": [0.05, 0.1, 1.0],
            "model__regressor__loss": ["linear", "square", "exponential"],
        }
    search = RandomizedSearchCV(
        build_pipeline(AdaBoostRegressor(random_state=D.RANDOM_STATE), preprocessor, target_transform),
        space,
        n_iter=min(n_iter, 6 if quick else 4),
        cv=GroupKFold(n_splits=folds),
        scoring="neg_root_mean_squared_error",
        n_jobs=n_jobs,
        random_state=D.RANDOM_STATE,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train, groups=groups)
    return search.best_params_, search


def prune_decision_tree(X_train, y_train, groups, preprocessor, target_transform,
                        base_params: Dict[str, object], folds: int, n_jobs: int,
                        max_candidates: int = 20) -> Dict[str, object]:
    """Cost-complexity pruning (post-pruning), the second half of Task 3.

    Pre-pruning = the max_depth / min_samples_leaf grid above.
    Post-pruning = walk the pruning path of the tree the grid search actually
    chose, and cut it at the ccp_alpha with the best grouped 5-fold CV RMSE.

    Two things have to hold for the chosen alpha to mean anything:

    * the path must come from the tuned tree's own shape. A fully grown tree's
      alphas live on a different scale, and its largest alpha is always the one
      that prunes everything back to the root, so a search over that path ends
      up choosing "delete the tree" whenever the full tree overfits;
    * alpha = 0 (the tuned tree, unpruned) is a candidate like any other, so a
      pruned tree is only kept when it actually beats the tree it prunes.
    """
    prep = preprocessor
    X_prepared = prep.fit_transform(X_train)
    func, inverse = D.target_transform(target_transform)
    max_depth = base_params.get("model__regressor__max_depth")
    min_samples_leaf = base_params.get("model__regressor__min_samples_leaf", 1)

    def tuned_tree(alpha: float) -> DecisionTreeRegressor:
        """The grid search's tree, with the pruning alpha under test."""
        return DecisionTreeRegressor(
            random_state=D.RANDOM_STATE,
            max_depth=None if max_depth is None else int(max_depth),
            min_samples_leaf=int(min_samples_leaf),
            ccp_alpha=float(alpha),
        )

    path = tuned_tree(0.0).cost_complexity_pruning_path(X_prepared, func(y_train.values))
    alphas = np.unique(path.ccp_alphas)
    alphas = alphas[alphas > 0]
    if len(alphas) == 0:
        return {"ccp_alpha": 0.0, "note": "no positive alpha available"}
    if len(alphas) > max_candidates:
        idx = np.unique(np.linspace(0, len(alphas) - 1, max_candidates).astype(int))
        alphas = alphas[idx]
    # alpha = 0 goes first: it is the baseline every pruned tree has to beat.
    alphas = np.concatenate(([0.0], alphas))

    records = []
    for alpha in alphas:
        candidate = TransformedTargetRegressor(
            regressor=tuned_tree(alpha),
            func=func,
            inverse_func=inverse,
        )
        scores = cross_val_score(
            candidate,
            X_prepared,
            y_train.values,
            cv=GroupKFold(n_splits=folds),
            groups=groups,
            scoring="neg_root_mean_squared_error",
            n_jobs=n_jobs,
        )
        records.append({"ccp_alpha": float(alpha), "cv_rmse": float(-scores.mean())})
    # ties go to the smaller alpha, i.e. to the tree that is pruned less.
    best = min(records, key=lambda r: (r["cv_rmse"], r["ccp_alpha"]))
    return {
        "ccp_alpha": best["ccp_alpha"],
        "cv_rmse": best["cv_rmse"],
        "candidates": records,
        "n_alphas_tested": len(records),
        "unpruned_cv_rmse_at_alpha_0": next(
            (r["cv_rmse"] for r in records if r["ccp_alpha"] == 0.0), None
        ),
        "path_built_on": {
            "max_depth": None if max_depth is None else int(max_depth),
            "min_samples_leaf": int(min_samples_leaf),
        },
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw/AB_NYC_2019.csv")
    parser.add_argument("--outdir", default="results/regression")
    parser.add_argument("--modeldir", default="models/regression")
    parser.add_argument("--target-transform", choices=["log1p", "raw"], default="log1p")
    parser.add_argument(
        "--preprocessor",
        choices=["team", "shared", "provisional"],
        default="team",
        help="team/shared = the shared pipeline in src/preprocessing.py (default); "
             "provisional = the regression track's own stand-in, for comparison only",
    )
    parser.add_argument("--scale", choices=["standard", "minmax", "none"], default="standard")
    parser.add_argument("--cv", type=int, default=D.CV_FOLDS)
    parser.add_argument("--n-iter", type=int, default=4, help="RandomizedSearchCV iterations for AdaBoost")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--quick", action="store_true", help="tiny grids, for a smoke test")
    parser.add_argument("--skip-tuning", action="store_true")
    args = parser.parse_args(argv)

    _style()
    figdir = os.path.join(args.outdir, "figures")
    tabledir = os.path.join(args.outdir, "tables")
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(tabledir, exist_ok=True)
    os.makedirs(args.modeldir, exist_ok=True)

    started = time.time()
    print("=" * 78)
    print("Regression track - training run")
    print("=" * 78)

    # 1. data ---------------------------------------------------------------
    using_team = args.preprocessor in ("team", "shared")
    engineered: List[str] = []
    if using_team:
        team = T.load_data()
        train_df, test_df = team["train_df"], team["test_df"]
        clean_report, split_report = team["cleaning"], team["split"]
        numeric = team["feature_contract"]["numeric"]
        categorical = team["feature_contract"]["categorical"]
        contract_source = team["feature_contract"]["source"]
        engineered = team["feature_contract"]["engineered_numeric"]
        X_train, y_train = T.input_frame(train_df), T.target_series(train_df)
        X_test, y_test = T.input_frame(test_df), T.target_series(test_df)
        data_path = team["dataset_path"]
    else:
        data_path = args.data
        df_raw = D.load_raw(args.data)
        df, clean_report = D.base_clean(df_raw)
        train_df, test_df, split_report = D.group_split(df)
        numeric, categorical, contract_source = D.load_feature_contract()
        X_train, y_train = D.feature_frame(train_df, numeric, categorical)
        X_test, y_test = D.feature_frame(test_df, numeric, categorical)
    groups_train = train_df[T.GROUP_COL].values
    fingerprint = D.dataset_fingerprint(data_path)

    duplicates = clean_report.get("duplicate_ids_dropped", clean_report.get("duplicate_rows_dropped", 0))
    non_positive = clean_report["non_positive_price_dropped"]

    print("pipeline     : " + (
        "team shared pipeline (src/data.py + src/preprocessing.py)" if using_team
        else "PROVISIONAL stand-in (src/regression/provisional_preprocessing.py)"
    ))
    print(f"dataset      : {fingerprint['rows']} rows x {fingerprint['columns']} cols  md5={fingerprint['md5'][:12]}")
    print(f"after clean  : {clean_report['rows_clean']} rows "
          f"(dropped {duplicates} duplicates, {non_positive} non-positive prices)")
    print(f"split        : {split_report['rows_train']} train / {split_report['rows_test']} test, "
          f"host overlap = {split_report['host_overlap_between_train_and_test']}")
    print(f"features     : {len(numeric)} numeric + {len(categorical)} categorical "
          f"({contract_source})"
          + (f" + {len(engineered)} engineered inside the pipeline" if engineered else ""))
    print(f"target       : {D.TARGET}, transform = {args.target_transform}")
    if using_team and args.scale != "standard":
        print(f"note         : --scale {args.scale} is ignored by the shared pipeline "
              "(it owns its own scalers)")

    # 2. default models -----------------------------------------------------
    print("\n[1/5] default models on the test set")
    default_rows = []
    default_pipes = {}
    for name in MODEL_NAMES:
        prep = make_preprocessor(args, numeric, categorical)
        pipe = build_pipeline(fresh_model(name), prep, args.target_transform)
        row = evaluate(name, pipe, X_train, y_train, X_test, y_test)
        default_rows.append(row)
        default_pipes[name] = pipe
        print(f"  {DISPLAY[name]:<18} MAE ${row['MAE']:7.2f}  RMSE ${row['RMSE']:7.2f}  "
              f"R2 {row['R2']:6.3f}  fit {row['training_time_s']:5.1f}s")
    default_df = pd.DataFrame(default_rows)
    default_df.to_csv(os.path.join(tabledir, "metrics_default.csv"), index=False)

    # 3. tuning -------------------------------------------------------------
    print("\n[2/5] tuning (grouped 5-fold CV, metric = RMSE in dollars)")
    tuned_params: Dict[str, Dict[str, object]] = {
        "linear_regression": {
            "note": "LinearRegression has no hyperparameters to tune; its default form is the tuned form. "
                    "Adding Ridge/Lasso or polynomial terms would be a different model, outside the brief."
        }
    }
    search_reports: Dict[str, object] = {}

    if not args.skip_tuning:
        dt_best, dt_search = tune_decision_tree(
            X_train, y_train, groups_train,
            make_preprocessor(args, numeric, categorical),
            args.target_transform, args.cv, args.n_jobs, args.quick,
        )
        print(f"  decision tree  best: {dt_best}  cv_rmse=${-dt_search.best_score_:.2f}")
        tuned_params["decision_tree"] = dict(dt_best)
        search_reports["decision_tree"] = {
            "best_cv_rmse": float(-dt_search.best_score_),
            "best_params": {k: (None if v is None else v) for k, v in dt_best.items()},
            "n_candidates": len(dt_search.cv_results_["params"]),
            "search": "GridSearchCV",
        }
        pd.DataFrame(dt_search.cv_results_).to_csv(
            os.path.join(tabledir, "gridsearch_decision_tree.csv"), index=False
        )

        ada_best, ada_search = tune_adaboost(
            X_train, y_train, groups_train,
            make_preprocessor(args, numeric, categorical),
            args.target_transform, args.cv, args.n_jobs, args.n_iter, args.quick,
        )
        print(f"  adaboost       best: {ada_best}  cv_rmse=${-ada_search.best_score_:.2f}")
        tuned_params["adaboost"] = dict(ada_best)
        search_reports["adaboost"] = {
            "best_cv_rmse": float(-ada_search.best_score_),
            "best_params": {k: (None if v is None else v) for k, v in ada_best.items()},
            "n_candidates": len(ada_search.cv_results_["params"]),
            "search": "RandomizedSearchCV",
        }
        pd.DataFrame(ada_search.cv_results_).to_csv(
            os.path.join(tabledir, "randomsearch_adaboost.csv"), index=False
        )

        # 3b. post-pruning of the tree
        print("\n[3/5] cost-complexity pruning of the decision tree")
        pruning = prune_decision_tree(
            X_train, y_train, groups_train,
            make_preprocessor(args, numeric, categorical),
            args.target_transform, dt_best, args.cv, args.n_jobs,
        )
        baseline = pruning.get("unpruned_cv_rmse_at_alpha_0")
        print(f"  chosen ccp_alpha = {pruning['ccp_alpha']:.6g}  "
              f"cv_rmse = ${pruning['cv_rmse']:.2f}"
              + (f"  (unpruned tuned tree: ${baseline:.2f})" if baseline is not None else ""))
        pd.DataFrame(pruning.get("candidates", [])).to_csv(
            os.path.join(tabledir, "decision_tree_pruning_path.csv"), index=False
        )
        tuned_params["decision_tree"]["model__regressor__ccp_alpha"] = pruning["ccp_alpha"]
        search_reports["decision_tree"]["pruning"] = {
            "ccp_alpha": pruning["ccp_alpha"],
            "cv_rmse_after_pruning": pruning["cv_rmse"],
            "cv_rmse_unpruned": pruning.get("unpruned_cv_rmse_at_alpha_0"),
            "n_alphas_tested": pruning["n_alphas_tested"],
            "path_built_on": pruning.get("path_built_on"),
        }
    else:
        pruning = {}

    # 4. tuned models -------------------------------------------------------
    print("\n[4/5] tuned models on the same test set")
    tuned_rows = []
    tuned_pipes = {}
    cv_rows = []
    for name in MODEL_NAMES:
        prep = make_preprocessor(args, numeric, categorical)
        model = fresh_model(name)
        params = {k.replace("model__regressor__", ""): v for k, v in tuned_params.get(name, {}).items()
                  if k.startswith("model__regressor__")}
        if params:
            model.set_params(**params)
        pipe = build_pipeline(model, prep, args.target_transform)
        row = evaluate(name, pipe, X_train, y_train, X_test, y_test)
        tuned_rows.append(row)
        tuned_pipes[name] = pipe
        cv_mean, cv_std = grouped_cv_rmse(pipe, X_train, y_train, groups_train, args.cv, args.n_jobs)
        cv_rows.append({"model": name, "cv_rmse_mean": round(cv_mean, 3), "cv_rmse_std": round(cv_std, 3)})
        row["cv_rmse_mean"] = round(cv_mean, 3)
        row["cv_rmse_std"] = round(cv_std, 3)
        print(f"  {DISPLAY[name]:<18} MAE ${row['MAE']:7.2f}  RMSE ${row['RMSE']:7.2f}  "
              f"R2 {row['R2']:6.3f}  cv ${cv_mean:7.2f} +/- {cv_std:5.2f}")

    tuned_df = pd.DataFrame(tuned_rows)
    tuned_df.to_csv(os.path.join(tabledir, "metrics_tuned.csv"), index=False)
    pd.DataFrame(cv_rows).to_csv(os.path.join(tabledir, "cv_5fold_grouped.csv"), index=False)

    # 5. save artifacts -----------------------------------------------------
    print("\n[5/5] saving models (preprocessing + model in one joblib file)")
    saved = {}
    for name in MODEL_NAMES:
        path = os.path.join(args.modeldir, f"{name}.joblib")
        joblib.dump(tuned_pipes[name], path, compress=3)
        saved[name] = {"path": path, "file_kb": round(os.path.getsize(path) / 1024.0, 1)}
        print(f"  {path}  ({saved[name]['file_kb']} KB)")

    # Bonus: automatic model selection on validation RMSE, never on test
    best_name = min(cv_rows, key=lambda r: r["cv_rmse_mean"])["model"]
    best_path = os.path.join(args.modeldir, "best_regression_model.joblib")
    joblib.dump(tuned_pipes[best_name], best_path, compress=3)
    selection = {
        "selected_model": best_name,
        "selected_display_name": DISPLAY[best_name],
        "criterion": "lowest mean grouped 5-fold CV RMSE on the training set (validation), not the test set",
        "cv_rmse_mean": next(r["cv_rmse_mean"] for r in cv_rows if r["model"] == best_name),
        "cv_rmse_std": next(r["cv_rmse_std"] for r in cv_rows if r["model"] == best_name),
        "test_set_used_for_selection": False,
        "all_candidates": cv_rows,
        "saved_as": best_path,
        "caveat": "the tuned models were chosen on this same CV, so these CV numbers are slightly "
                  "optimistic; nested CV would be the strict version of this comparison.",
    }
    with open(os.path.join(args.outdir, "model_selection.json"), "w", encoding="utf-8") as fh:
        json.dump(selection, fh, indent=2)
    print(f"  best model by validation RMSE: {DISPLAY[best_name]} -> {best_path}")

    # 6. figures ------------------------------------------------------------
    y_pred_tuned = {name: tuned_pipes[name].predict(X_test) for name in MODEL_NAMES}
    fig_actual_vs_predicted(y_pred_tuned, y_test.values, os.path.join(figdir, "actual_vs_predicted.png"))
    fig_residuals(
        y_pred_tuned,
        y_test.values,
        os.path.join(figdir, "residual_plot.png"),
        os.path.join(figdir, "residual_distribution.png"),
    )
    fig_metrics_comparison(tuned_df, os.path.join(figdir, "metrics_comparison.png"))
    fig_timing_size(tuned_df, os.path.join(figdir, "training_time_model_size.png"))
    if "decision_tree" in tuned_pipes:
        drew = fig_tree(tuned_pipes["decision_tree"], os.path.join(figdir, "decision_tree_visualization.png"))
        print(f"  tree figure: {'written' if drew else 'skipped (no tree_)'}")

    # 7. run metadata -------------------------------------------------------
    metadata = {
        "run_finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_seconds": round(time.time() - started, 1),
        "status": ("team shared pipeline - final" if using_team
                   else "provisional preprocessing - comparison run only, not for submission"),
        "preprocessing_source": args.preprocessor,
        "pipeline": {
            "data_module": "src/data.py" if using_team else "src/regression/contract.py",
            "preprocessing_module": ("src/preprocessing.py" if using_team
                                     else "src/regression/provisional_preprocessing.py"),
            "engineered_features": engineered,
            "dropped_vs_provisional": (["days_since_last_review", "has_reviews (from last_review)"]
                                       if using_team else []),
        },
        "feature_contract": {"numeric": numeric, "categorical": categorical, "source": contract_source},
        "target_transform": args.target_transform,
        "scale": args.scale,
        "random_state": D.RANDOM_STATE,
        "cv": {"type": "GroupKFold", "folds": args.cv, "group": D.GROUP_COL},
        "dataset": fingerprint,
        "cleaning": clean_report,
        "split": split_report,
        "tuned_params": {k: {kk: vv for kk, vv in v.items()} for k, v in tuned_params.items()},
        "search_reports": search_reports,
        "saved_models": saved,
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    with open(os.path.join(args.outdir, "run_metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=str)

    comparison = tuned_df[["model", "MAE", "MSE", "RMSE", "R2", "cv_rmse_mean", "cv_rmse_std",
                           "training_time_s", "inference_time_per_1k_rows_ms", "model_size_kb"]].copy()
    comparison.to_csv(os.path.join(tabledir, "metrics_comparison.csv"), index=False)

    print("\n" + "=" * 78)
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print("=" * 78)
    print(f"figures : {figdir}")
    print(f"tables  : {tabledir}")
    print(f"models  : {args.modeldir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
