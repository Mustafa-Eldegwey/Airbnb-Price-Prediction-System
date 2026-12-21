"""Row accounting: every row that leaves the dataset is counted and justified.

The question this answers, in one table: 48,895 rows in the Kaggle file, how
many reached each regression model, and why did the rest go?

    python src/data_audit.py                    # team shared pipeline (default)
    python src/data_audit.py --pipeline provisional

Writes results/regression/tables/data_audit.csv and data_audit.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.regression import contract as D  # noqa: E402
from src.regression import team_pipeline as T  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pipeline", choices=["team", "shared", "provisional"], default="team")
    parser.add_argument("--data", default="data/raw/AB_NYC_2019.csv")
    parser.add_argument("--outdir", default="results/regression")
    args = parser.parse_args(argv)

    os.makedirs(os.path.join(args.outdir, "tables"), exist_ok=True)
    using_team = args.pipeline in ("team", "shared")

    if using_team:
        team = T.load_data()
        raw = T.load_raw_data()
        data_path = team["dataset_path"]
        clean_report = team["cleaning"]
        split_report = team["split"]
        numeric = team["feature_contract"]["numeric"]
        categorical = team["feature_contract"]["categorical"]
        contract = team["feature_contract"]["source"]
        price_source = team["train_df"]
        engineered = team["feature_contract"]["engineered_numeric"]
        dropped_columns = clean_report["columns_dropped"]
        duplicates = clean_report["duplicate_rows_dropped"]
    else:
        data_path = args.data
        raw = D.load_raw(data_path)
        clean, clean_report = D.base_clean(raw)
        train_df, test_df, split_report = D.group_split(clean)
        numeric, categorical, contract = D.load_feature_contract()
        price_source = clean
        engineered = []
        dropped_columns = []
        duplicates = clean_report["duplicate_ids_dropped"]

    rows = []

    def add(step: str, rows_before: int, rows_after: int, reason: str, reason_ar: str = ""):
        rows.append(
            {
                "step": step,
                "rows_before": rows_before,
                "rows_removed": rows_before - rows_after,
                "rows_after": rows_after,
                "reason": reason,
                "reason_ar": reason_ar or reason,
            }
        )

    md5 = D.file_md5(data_path)[:12]
    add("source file (AB_NYC_2019.csv)", len(raw), len(raw),
        f"as downloaded from Kaggle, md5 {md5}",
        f"الملف الأصلي من Kaggle، بصمة md5 {md5}")
    add("drop duplicate rows", len(raw), len(raw) - duplicates,
        f"{duplicates} duplicated rows (the shared cleaning drops whole-row duplicates)",
        f"{duplicates} صف مكرر بالكامل (التنظيف المشترك بيحذف الصفوف المكررة)")
    before_price = len(raw) - duplicates
    add("drop non-positive price", before_price, clean_report["rows_clean"],
        f"{clean_report['non_positive_price_dropped']} listings with price <= 0 (cannot be a nightly price)",
        f"{clean_report['non_positive_price_dropped']} عقار سعره صفر أو أقل، وده مش سعر ليلي منطقي")
    add("outliers", clean_report["rows_clean"], clean_report["rows_clean"],
        "none removed - the team rule forbids deleting an outlier just because it is large; "
        "outlier treatment is Malak's task (E02)",
        "مفيش صف اتشال: قاعدة التيم بتمنع حذف Outlier لمجرد إنه كبير، ومعالجتها مسؤولية Malak (تجربة E02)")
    add("missing values", clean_report["rows_clean"], clean_report["rows_clean"],
        "none removed - imputed inside the shared pipeline (median / most-frequent / constant 0 "
        "for reviews_per_month), so no row is lost",
        "مفيش صف اتشال: التعويض بيحصل جوه الـPipeline المشترك، فمفيش صف بيضيع")
    if dropped_columns:
        add("drop non-model columns", clean_report["rows_clean"], clean_report["rows_clean"],
            "0 rows lost: " + ", ".join(dropped_columns) + " are dropped as columns, not rows "
            "(id/name/host_name are identifiers, last_review is a raw date)",
            "0 صف: " + ", ".join(dropped_columns) + " بتتشال كأعمدة مش كصفوف")
    add("grouped train/test split", clean_report["rows_clean"],
        split_report["rows_train"] + split_report["rows_test"],
        f"{split_report['rows_train']} train / {split_report['rows_test']} test, no host on both sides",
        f"{split_report['rows_train']:,} للتدريب و {split_report['rows_test']:,} للاختبار، ومفيش مضيف في الاتجاهين")
    add("rows entering each model (train)", split_report["rows_train"], split_report["rows_train"],
        "same rows for all three regression models",
        "نفس الصفوف للتلات موديلات، عشان المقارنة تبقى عادلة")
    add("rows used for the reported test metrics", split_report["rows_test"], split_report["rows_test"],
        "same test rows for all three regression models",
        "نفس صفوف الاختبار للتلات موديلات")

    audit = pd.DataFrame(rows)
    audit.to_csv(os.path.join(args.outdir, "tables", "data_audit.csv"), index=False)

    missingness = {
        column: int(raw[column].isna().sum())
        for column in (numeric + categorical)
        if column in raw.columns
    }
    payload = {
        "pipeline": "team shared (src/data.py + src/preprocessing.py)" if using_team else "provisional stand-in",
        "source_rows": int(len(raw)),
        "rows_used": int(clean_report["rows_clean"]),
        "rows_dropped_total": int(len(raw) - clean_report["rows_clean"]),
        "rows_dropped_pct": round((len(raw) - clean_report["rows_clean"]) / len(raw) * 100, 4),
        "steps": rows,
        "missing_values_per_input_column_in_source": missingness,
        "note_on_missing": "reviews_per_month is missing for the listings that never got a review; "
                           "the shared pipeline fills it with 0 and the shared cleaning drops "
                           "last_review, so no row is lost for missing values.",
        "split": split_report,
        "cleaning": clean_report,
        "feature_contract": {
            "numeric": numeric,
            "categorical": categorical,
            "source": contract,
            "engineered_inside_pipeline": engineered,
        },
        "price_summary_after_cleaning": {
            "mean": round(float(price_source[D.TARGET].mean()), 2),
            "median": round(float(price_source[D.TARGET].median()), 2),
            "p95": round(float(price_source[D.TARGET].quantile(0.95)), 2),
            "max": float(price_source[D.TARGET].max()),
        },
    }
    with open(os.path.join(args.outdir, "data_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print(audit.to_string(index=False))
    print()
    print(f"rows in file      : {len(raw):,}")
    print(f"rows used         : {clean_report['rows_clean']:,}  "
          f"({payload['rows_dropped_total']} dropped, {payload['rows_dropped_pct']}%)")
    print(f"train / test      : {split_report['rows_train']:,} / {split_report['rows_test']:,}")
    print(f"missing per column: {missingness}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
