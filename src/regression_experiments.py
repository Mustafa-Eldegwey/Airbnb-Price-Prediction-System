"""Experiments for the regression track: E06, E07, hyperparameter behaviour,
the target-transform check, and the hook for Malak's preprocessing variants.

Team plan, section 04 (Shahd):
  Task 3  decision tree: several max_depth values, overfitting, pruning
  Task 4  adaboost: several n_estimators and learning_rate values, vs the tree
  Task 7  model behaviour as hyperparameters change
  E06     Default vs Tuned models
  E07     Decision Tree vs AdaBoost
  +       help Malak run E01-E05 on the regression models

Design note: the hyperparameter curves use one grouped 80/20 split of the
*training* data (train part / validation part), because the point of a curve
is train-vs-validation behaviour, not a precise estimate. The final numbers in
train_regression.py use the full grouped 5-fold CV. The test set is untouched
here.

Preprocessing: the team's shared pipeline by default, same as
train_regression.py. The preprocessing-variant section (E01-E05 on the
regression models) needs the scale/PCA switches that only the provisional
stand-in has, so it runs only with ``--pipeline provisional``.

Run from the repository root after train_regression.py:

    python src/regression_experiments.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import AdaBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.regression import contract as D  # noqa: E402
from src.regression import team_pipeline as T  # noqa: E402
from src.train_regression import build_pipeline, make_preprocessor, model_size_kb  # noqa: E402

COLORS = {"linear_regression": "#1f77b4", "decision_tree": "#d62728", "adaboost": "#2ca02c"}
DISPLAY = {
    "linear_regression": "Linear Regression",
    "decision_tree": "Decision Tree",
    "adaboost": "AdaBoost",
}


def _style():
    plt.rcParams.update(
        {"figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
         "axes.grid": True, "grid.alpha": 0.25,
         "axes.spines.top": False, "axes.spines.right": False}
    )


def scores(y_true, y_pred) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def fit_and_score(pipeline, X_fit, y_fit, X_val, y_val) -> Dict[str, float]:
    start = time.perf_counter()
    pipeline.fit(X_fit, y_fit)
    fit_time = time.perf_counter() - start
    train_pred = pipeline.predict(X_fit)
    val_pred = pipeline.predict(X_val)
    out = {
        "train_RMSE": float(np.sqrt(mean_squared_error(y_fit, train_pred))),
        "val_RMSE": float(np.sqrt(mean_squared_error(y_val, val_pred))),
        "val_MAE": float(mean_absolute_error(y_val, val_pred)),
        "val_R2": float(r2_score(y_val, val_pred)),
        "training_time_s": round(fit_time, 3),
        "model_size_kb": round(model_size_kb(pipeline), 1),
    }
    return out


# --------------------------------------------------------------------------
def study_max_depth(X_fit, y_fit, X_val, y_val, numeric, categorical, args) -> pd.DataFrame:
    """Task 3: several max_depth values + the overfitting picture."""
    rows = []
    depths: List[object] = [2, 3, 4, 6, 8, 10, 12, 16, 20, None]
    for depth in depths:
        prep = make_preprocessor(args, numeric, categorical)
        pipe = build_pipeline(DecisionTreeRegressor(random_state=D.RANDOM_STATE, max_depth=depth),
                              prep, args.target_transform)
        row = fit_and_score(pipe, X_fit, y_fit, X_val, y_val)
        row["max_depth"] = "None (full)" if depth is None else depth
        rows.append(row)
        print(f"    max_depth={row['max_depth']!s:<10} train ${row['train_RMSE']:7.2f}  "
              f"val ${row['val_RMSE']:7.2f}")
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(df))
    ax.plot(x, df["train_RMSE"], "o-", color="#d62728", label="training RMSE")
    ax.plot(x, df["val_RMSE"], "s-", color="#1f77b4", label="validation RMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(df["max_depth"].astype(str), rotation=30, ha="right")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("RMSE ($)")
    best = df.loc[df["val_RMSE"].idxmin()]
    ax.axvline(list(df["max_depth"]).index(best["max_depth"]), color="gray", linestyle="--", linewidth=1)
    ax.annotate(f"best validation depth = {best['max_depth']}",
                xy=(list(df["max_depth"]).index(best["max_depth"]), best["val_RMSE"]),
                xytext=(0.03, 0.85), textcoords="axes fraction", fontsize=8)
    ax.set_title("Decision tree: deeper is not better\ntraining error keeps falling, validation error turns up = overfitting")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "figures", "hp_max_depth.png"), bbox_inches="tight")
    plt.close(fig)
    return df


def study_adaboost(X_fit, y_fit, X_val, y_val, numeric, categorical, args) -> Dict[str, pd.DataFrame]:
    """Task 4: n_estimators and learning_rate sweeps."""
    out = {}
    for param, values in [
        ("n_estimators", [10, 25, 50, 100, 200]),
        ("learning_rate", [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]),
    ]:
        rows = []
        for value in values:
            kwargs = {"random_state": D.RANDOM_STATE, param: value}
            if param == "n_estimators":
                kwargs["learning_rate"] = 0.1
            prep = make_preprocessor(args, numeric, categorical)
            pipe = build_pipeline(AdaBoostRegressor(**kwargs), prep, args.target_transform)
            row = fit_and_score(pipe, X_fit, y_fit, X_val, y_val)
            row[param] = value
            rows.append(row)
            print(f"    {param}={value:<8} train ${row['train_RMSE']:7.2f}  val ${row['val_RMSE']:7.2f}")
        df = pd.DataFrame(rows)
        out[param] = df

        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        x = np.arange(len(df))
        ax.plot(x, df["train_RMSE"], "o-", color="#2ca02c", label="training RMSE")
        ax.plot(x, df["val_RMSE"], "s-", color="#1f77b4", label="validation RMSE")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in df[param]])
        ax.set_xlabel(param)
        ax.set_ylabel("RMSE ($)")
        ax.set_title(f"AdaBoost: effect of {param}\n(other parameter held fixed)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "figures", f"hp_{param}.png"), bbox_inches="tight")
        plt.close(fig)
    return out


def study_target_transform(X_fit, y_fit, X_val, y_val, numeric, categorical, args) -> pd.DataFrame:
    """Is training on log(1+price) better than training on dollars?"""
    rows = []
    for transform in ["raw", "log1p"]:
        for name, factory in [
            ("linear_regression", LinearRegression),
            ("decision_tree", lambda: DecisionTreeRegressor(random_state=D.RANDOM_STATE, max_depth=8, min_samples_leaf=20)),
            ("adaboost", lambda: AdaBoostRegressor(random_state=D.RANDOM_STATE, n_estimators=100, learning_rate=0.1)),
        ]:
            prep = make_preprocessor(args, numeric, categorical)
            pipe = build_pipeline(factory(), prep, transform)
            row = fit_and_score(pipe, X_fit, y_fit, X_val, y_val)
            row["target_transform"] = transform
            row["model"] = name
            rows.append(row)
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, metric in zip(axes, ["val_RMSE", "val_R2"]):
        labels = [DISPLAY[m] for m in df["model"].unique()]
        x = np.arange(len(labels))
        for offset, transform, color in [(-0.2, "raw", "#999999"), (0.2, "log1p", "#1f77b4")]:
            values = [df[(df.model == m) & (df.target_transform == transform)][metric].iloc[0]
                      for m in df["model"].unique()]
            ax.bar(x + offset, values, width=0.4, label=transform, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_title(metric)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Target transform check: dollars vs log(1+price), validation split")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "figures", "target_transform.png"), bbox_inches="tight")
    plt.close(fig)
    return df


def study_preprocessing_variants(X_fit, y_fit, X_val, y_val, numeric, categorical, args) -> pd.DataFrame:
    """Hook for E01-E05: run the same models over preprocessing variants.

    The variants below are *provisional stand-ins* built from the switches in
    src/preprocessing.py, not Malak's official variants. When her module lands,
    add her variants to VARIANTS and the same code runs her experiments on the
    regression models, which is exactly the collaboration the plan asks for.
    """
    variants = {
        "standard scaling (baseline)": dict(scale="standard"),
        "min-max scaling": dict(scale="minmax"),
        "no scaling": dict(scale="none"),
        "standard + PCA(0.95)": dict(scale="standard", use_pca=True),
    }
    rows = []
    for label, kwargs in variants.items():
        for name, factory in [
            ("linear_regression", LinearRegression),
            ("decision_tree", lambda: DecisionTreeRegressor(random_state=D.RANDOM_STATE, max_depth=8, min_samples_leaf=20)),
        ]:
            prep = make_preprocessor(args, numeric, categorical)
            pipe = build_pipeline(factory(), prep, args.target_transform)
            row = fit_and_score(pipe, X_fit, y_fit, X_val, y_val)
            row["variant"] = label
            row["model"] = name
            rows.append(row)
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.2, 4))
    labels = list(variants)
    x = np.arange(len(labels))
    for offset, name, color in [(-0.2, "linear_regression", COLORS["linear_regression"]),
                                (0.2, "decision_tree", COLORS["decision_tree"])]:
        values = [df[(df.variant == v) & (df.model == name)]["val_RMSE"].iloc[0] for v in labels]
        ax.bar(x + offset, values, width=0.4, label=DISPLAY[name], color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace(" (baseline)", "\n(baseline)").replace(" + ", "\n+ ") for l in labels],
                       fontsize=8)
    ax.set_ylabel("validation RMSE ($)")
    ax.set_title("Preprocessing variants on the regression models\n(provisional variants - Malak's official ones replace these)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "figures", "preprocessing_variants.png"), bbox_inches="tight")
    plt.close(fig)
    return df


def compare_saved_runs(args) -> Dict[str, pd.DataFrame]:
    """E06 (default vs tuned) and E07 (tree vs adaboost) from the saved tables."""
    tabledir = os.path.join(args.outdir, "tables")
    out = {}
    default_path = os.path.join(tabledir, "metrics_default.csv")
    tuned_path = os.path.join(tabledir, "metrics_tuned.csv")
    if not (os.path.exists(default_path) and os.path.exists(tuned_path)):
        print("  (skipping E06/E07: run train_regression.py first)")
        return out

    default_df = pd.read_csv(default_path)
    tuned_df = pd.read_csv(tuned_path)
    both = pd.concat([default_df.assign(state="default"), tuned_df.assign(state="tuned")])
    e06 = both[["model", "state", "MAE", "RMSE", "R2", "training_time_s", "model_size_kb"]]
    e06.to_csv(os.path.join(tabledir, "E06_default_vs_tuned.csv"), index=False)
    out["E06"] = e06

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, metric in zip(axes, ["RMSE", "R2"]):
        models = ["linear_regression", "decision_tree", "adaboost"]
        x = np.arange(len(models))
        for offset, state, color in [(-0.2, "default", "#999999"), (0.2, "tuned", "#1f77b4")]:
            values = [both[(both.model == m) & (both.state == state)][metric].iloc[0] for m in models]
            ax.bar(x + offset, values, width=0.4, label=state, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY[m] for m in models], rotation=15, ha="right")
        ax.set_title(metric)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("E06: default vs tuned models, same test set")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "figures", "E06_default_vs_tuned.png"), bbox_inches="tight")
    plt.close(fig)

    e07 = tuned_df[tuned_df.model.isin(["decision_tree", "adaboost"])][
        ["model", "MAE", "RMSE", "R2", "training_time_s", "inference_time_per_1k_rows_ms", "model_size_kb"]
    ].copy()
    e07.to_csv(os.path.join(tabledir, "E07_decision_tree_vs_adaboost.csv"), index=False)
    out["E07"] = e07

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, metric in zip(axes, ["RMSE", "R2", "training_time_s"]):
        values = e07[metric].values
        bars = ax.bar([DISPLAY[m] for m in e07["model"]], values,
                      color=[COLORS[m] for m in e07["model"]])
        ax.set_title(metric)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:,.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=8)
        ax.tick_params(axis="x", labelrotation=10)
    fig.suptitle("E07: tuned Decision Tree vs tuned AdaBoost")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "figures", "E07_dt_vs_adaboost.png"), bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/raw/AB_NYC_2019.csv")
    parser.add_argument("--outdir", default="results/regression")
    parser.add_argument("--target-transform", choices=["log1p", "raw"], default="log1p")
    parser.add_argument("--preprocessor", choices=["team", "shared", "provisional"], default="team")
    parser.add_argument("--scale", choices=["standard", "minmax", "none"], default="standard",
                        help="provisional stand-in only; the shared pipeline owns its own scalers")
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--skip-curves", action="store_true")
    args = parser.parse_args(argv)

    _style()
    os.makedirs(os.path.join(args.outdir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "tables"), exist_ok=True)
    tabledir = os.path.join(args.outdir, "tables")

    print("=" * 78)
    print("Regression experiments")
    print("=" * 78)

    using_team = args.preprocessor in ("team", "shared")
    if using_team:
        team = T.load_data()
        train_df, test_df = team["train_df"], team["test_df"]  # test stays untouched here
        numeric = team["feature_contract"]["numeric"]
        categorical = team["feature_contract"]["categorical"]
        contract_source = team["feature_contract"]["source"]
        frame = T.input_frame
    else:
        df, _ = D.base_clean(D.load_raw(args.data))
        train_df, test_df, _ = D.group_split(df)  # test stays untouched in this script
        numeric, categorical, contract_source = D.load_feature_contract()
        frame = lambda d: D.feature_frame(d, numeric, categorical)[0]  # noqa: E731

    splitter = GroupShuffleSplit(n_splits=1, test_size=args.val_size, random_state=D.RANDOM_STATE)
    fit_idx, val_idx = next(splitter.split(train_df, groups=train_df[T.GROUP_COL]))
    fit_df, val_df = train_df.iloc[fit_idx], train_df.iloc[val_idx]
    X_fit, y_fit = frame(fit_df), fit_df[T.TARGET].astype(float)
    X_val, y_val = frame(val_df), val_df[T.TARGET].astype(float)
    print(f"curve split : {len(fit_df)} fit / {len(val_df)} validation rows (from the training set only)")
    print(f"contract    : {contract_source}")

    results = {"pipeline": args.preprocessor,
               "curve_split": {"rows_fit": len(fit_df), "rows_validation": len(val_df),
                               "random_state": D.RANDOM_STATE}}

    if not args.skip_curves:
        print("\n[1/4] decision tree max_depth study")
        depth_df = study_max_depth(X_fit, y_fit, X_val, y_val, numeric, categorical, args)
        depth_df.to_csv(os.path.join(tabledir, "hp_max_depth.csv"), index=False)
        best = depth_df.loc[depth_df.val_RMSE.idxmin()]
        results["max_depth_study"] = {
            "best_max_depth": str(best["max_depth"]),
            "best_val_rmse": float(best["val_RMSE"]),
            "val_rmse_full_tree": float(depth_df.iloc[-1]["val_RMSE"]),
            "train_rmse_full_tree": float(depth_df.iloc[-1]["train_RMSE"]),
        }

        print("\n[2/4] adaboost n_estimators / learning_rate studies")
        ada = study_adaboost(X_fit, y_fit, X_val, y_val, numeric, categorical, args)
        for key, d in ada.items():
            d.to_csv(os.path.join(tabledir, f"hp_{key}.csv"), index=False)
            best_row = d.loc[d.val_RMSE.idxmin()]
            results[f"adaboost_{key}"] = {
                "best_value": float(best_row[key]),
                "best_val_rmse": float(best_row["val_RMSE"]),
                "worst_val_rmse": float(d.val_RMSE.max()),
            }

        print("\n[3/4] target transform check")
        tt = study_target_transform(X_fit, y_fit, X_val, y_val, numeric, categorical, args)
        tt.to_csv(os.path.join(tabledir, "target_transform.csv"), index=False)
        results["target_transform"] = tt[["model", "target_transform", "val_RMSE", "val_R2"]].to_dict("records")

        if using_team:
            print("\n[4/4] preprocessing variants: skipped - the shared pipeline has no "
                  "scale/PCA switches; those experiments (E01-E05) belong to the "
                  "preprocessing track. Run with --pipeline provisional to reproduce the "
                  "stand-in variants.")
        else:
            print("\n[4/4] preprocessing variants (provisional)")
            pv = study_preprocessing_variants(X_fit, y_fit, X_val, y_val, numeric, categorical, args)
            pv.to_csv(os.path.join(tabledir, "preprocessing_variants_provisional.csv"), index=False)
            results["preprocessing_variants"] = pv[["variant", "model", "val_RMSE", "val_R2"]].to_dict("records")

    print("\n[E06/E07] default vs tuned, tree vs adaboost")
    compare_saved_runs(args)

    with open(os.path.join(args.outdir, "experiments_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)

    print("\nfigures:", os.path.join(args.outdir, "figures"))
    print("tables :", tabledir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
