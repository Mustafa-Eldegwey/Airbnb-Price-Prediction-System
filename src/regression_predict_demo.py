"""How to use a saved regression model - the integration example for the app.

This is *not* Mostafa's src/predict.py. It is a small, working example of the
contract he needs: one joblib file per model, containing preprocessing + model,
so a raw row goes in and a nightly price in dollars comes out.

Two ways to call it:

    # a CSV of listings (same columns as AB_NYC_2019.csv)
    python src/regression_predict_demo.py --model models/regression/best_regression_model.joblib \
        --csv samples/sample_new_listings.csv

    # one listing, the way a Streamlit form would send it
    python src/regression_predict_demo.py --model models/regression/linear_regression.joblib --demo
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.regression import contract as D  # noqa: E402
from src.regression import team_pipeline as T  # noqa: E402

# One listing as a manual-prediction form would collect it: exactly the ten
# columns in src/config.FEATURES, which is also what src/validation.py accepts.
EXAMPLE_LISTING = {
    "latitude": 40.75362,
    "longitude": -73.98377,
    "minimum_nights": 3,
    "number_of_reviews": 45,
    "reviews_per_month": 0.38,
    "calculated_host_listings_count": 2,
    "availability_365": 355,
    "neighbourhood_group": "Manhattan",
    "neighbourhood": "Midtown",
    "room_type": "Entire home/apt",
}


def prepare_input(df: pd.DataFrame, numeric, categorical, pipeline: str = "team") -> pd.DataFrame:
    """Check the input against the model's contract before predicting.

    A missing column is a bug in the caller, not something to paper over: the
    app must show a clear message instead of a stack trace.
    """
    df = df.copy()
    if pipeline in ("team", "shared"):
        # The shared pipeline derives its own engineered features, so the input
        # is exactly src.config.FEATURES.
        return T.input_frame(df)
    if "last_review" in df.columns and "days_since_last_review" not in df.columns:
        last_review = pd.to_datetime(df["last_review"], errors="coerce")
        reference = last_review.max()
        df["days_since_last_review"] = (reference - last_review).dt.days
        df["has_reviews"] = last_review.notna().astype(int)
    required = list(numeric) + list(categorical)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "input is missing required columns: " + ", ".join(missing) +
            ". Required: " + ", ".join(required)
        )
    return df[required]


def predict(model_path: str, df: pd.DataFrame, pipeline: str = "team") -> pd.DataFrame:
    model = joblib.load(model_path)
    numeric, categorical, _ = D.load_feature_contract()
    X = prepare_input(df, numeric, categorical, pipeline)
    prices = model.predict(X)
    out = df.copy()
    out["predicted_price_per_night"] = prices.round(2)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="models/regression/best_regression_model.joblib")
    parser.add_argument("--csv", help="CSV with the raw AB_NYC_2019 columns")
    parser.add_argument("--demo", action="store_true", help="predict one hand-written listing")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--pipeline", choices=["team", "shared", "provisional"], default="team",
                        help="which pipeline the saved model was trained with")
    args = parser.parse_args(argv)

    if not os.path.exists(args.model):
        raise SystemExit(f"model not found: {args.model}. Run src/train_regression.py first.")

    if args.demo or not args.csv:
        result = predict(args.model, pd.DataFrame([EXAMPLE_LISTING]), args.pipeline)
        print(json.dumps(
            {
                "input": EXAMPLE_LISTING,
                "predicted_price_per_night": float(result["predicted_price_per_night"].iloc[0]),
                "model": args.model,
            },
            indent=2,
        ))
        return 0

    df = pd.read_csv(args.csv)
    out = predict(args.model, df, args.pipeline)
    columns = [c for c in ["neighbourhood_group", "room_type", "price", "predicted_price_per_night"] if c in out.columns]
    print(out[columns].head(args.limit).to_string(index=False))
    if "price" in out.columns:
        error = (out["price"] - out["predicted_price_per_night"]).abs()
        print(f"\nMAE on this file: ${error.mean():,.2f} over {len(out):,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
