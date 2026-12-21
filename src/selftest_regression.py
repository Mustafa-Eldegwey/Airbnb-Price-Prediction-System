"""Self-check: do the saved artifacts actually work?

Run this before saying the regression part is done:

    python src/selftest_regression.py                      # team shared pipeline
    python src/selftest_regression.py --pipeline provisional

It re-loads every saved model, predicts on the same held-out split the metrics
came from, and compares the result with the numbers written in
results/regression/tables/metrics_tuned.csv. A mismatch means the saved
artifact and the reported numbers are not the same thing, which is the one
failure mode that would embarrass the team in the discussion.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.regression import contract as D  # noqa: E402
from src.regression import team_pipeline as T  # noqa: E402

MODELS = ["linear_regression", "decision_tree", "adaboost"]
TOLERANCE = 0.02  # 2% relative difference is enough to catch a stale artifact


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", choices=["team", "shared", "provisional"], default="team")
    parser.add_argument("--data", default="data/raw/AB_NYC_2019.csv")
    parser.add_argument("--modeldir", default="models/regression")
    parser.add_argument("--outdir", default="results/regression")
    args = parser.parse_args(argv)

    data_path = args.data
    modeldir = args.modeldir
    outdir = args.outdir
    failures = []

    print("=" * 70)
    print("Self-check: regression artifacts")
    print("=" * 70)

    if not os.path.exists(data_path):
        print(f"FAIL  dataset missing at {data_path}")
        return 1
    if args.pipeline in ("team", "shared"):
        team = T.load_data()
        train_df, test_df = team["train_df"], team["test_df"]
        X_test, y_test = T.input_frame(test_df), T.target_series(test_df)
        contract = team["feature_contract"]["source"]
        n_rows = team["cleaning"]["rows_clean"]
    else:
        df, _ = D.base_clean(D.load_raw(data_path))
        train_df, test_df, _ = D.group_split(df)
        numeric, categorical, contract = D.load_feature_contract()
        X_test, y_test = D.feature_frame(test_df, numeric, categorical)
        n_rows = len(df)
    print(f"pipeline : {args.pipeline}")
    print(f"data     : {n_rows:,} rows, test = {len(test_df):,} rows, contract = {contract}")

    tuned_path = os.path.join(outdir, "tables", "metrics_tuned.csv")
    reported = pd.read_csv(tuned_path).set_index("model") if os.path.exists(tuned_path) else None
    if reported is None:
        failures.append(f"missing {tuned_path}")

    for name in MODELS:
        path = os.path.join(modeldir, f"{name}.joblib")
        if not os.path.exists(path):
            failures.append(f"missing model {path}")
            continue
        model = joblib.load(path)
        preds = model.predict(X_test)
        if len(preds) != len(y_test):
            failures.append(f"{name}: predicted {len(preds)} rows for {len(y_test)}")
            continue
        if not np.isfinite(preds).all():
            failures.append(f"{name}: non-finite predictions")
            continue
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        line = f"OK    {name:<18} MAE ${mae:7.2f}  R2 {r2:6.3f}"
        if reported is not None and name in reported.index:
            saved_mae = float(reported.loc[name, "MAE"])
            drift = abs(mae - saved_mae) / max(saved_mae, 1e-9)
            if drift > TOLERANCE:
                line = (f"FAIL  {name:<18} reloaded MAE ${mae:7.2f} but metrics_tuned.csv says "
                        f"${saved_mae:7.2f} ({drift*100:.1f}% off)")
                failures.append(line)
            else:
                line += f"   (matches metrics_tuned.csv, drift {drift*100:.2f}%)"
        print(line)

    best_path = os.path.join(modeldir, "best_regression_model.joblib")
    if os.path.exists(best_path):
        with open(os.path.join(outdir, "model_selection.json"), encoding="utf-8") as fh:
            selection = json.load(fh)
        best = joblib.load(best_path)
        best_pred = best.predict(X_test)
        print(f"OK    best model         {selection['selected_model']} "
              f"(chosen on validation RMSE ${selection['cv_rmse_mean']:,.2f})")
        # the bonus rule: selection must not have looked at the test set
        if selection.get("test_set_used_for_selection"):
            failures.append("best model was selected on the test set")
        if not np.isfinite(best_pred).all():
            failures.append("best model produced non-finite predictions")
    else:
        failures.append(f"missing {best_path}")

    figdir = os.path.join(outdir, "figures")
    expected_figures = [
        "actual_vs_predicted.png", "residual_plot.png", "residual_distribution.png",
        "metrics_comparison.png", "training_time_model_size.png", "decision_tree_visualization.png",
    ]
    for figure in expected_figures:
        path = os.path.join(figdir, figure)
        if not os.path.exists(path) or os.path.getsize(path) < 5000:
            failures.append(f"missing or too-small figure {path}")

    print("-" * 70)
    if failures:
        print("FAILURES:")
        for item in failures:
            print("  -", item)
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
