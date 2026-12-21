"""Row accounting: every row that leaves the dataset is counted and justified.

The question this answers, in one table: 48,895 rows in the Kaggle file, how
many reached each model, and why did the rest go?

    python src/data_audit.py

Writes results/regression/tables/data_audit.csv and data_audit.json.
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.regression import contract as D  # noqa: E402


def main() -> int:
    data_path = "data/raw/AB_NYC_2019.csv"
    outdir = "results/regression"
    os.makedirs(os.path.join(outdir, "tables"), exist_ok=True)

    raw = D.load_raw(data_path)
    clean, clean_report = D.base_clean(raw)
    train_df, test_df, split_report = D.group_split(clean)
    numeric, categorical, contract = D.load_feature_contract()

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

    add("source file (AB_NYC_2019.csv)", len(raw), len(raw),
        "as downloaded from Kaggle, md5 " + D.file_md5(data_path)[:12],
        "الملف الأصلي من Kaggle، بصمة md5 " + D.file_md5(data_path)[:12])
    add("drop duplicate listing ids", len(raw), len(raw) - clean_report["duplicate_ids_dropped"],
        f"{clean_report['duplicate_ids_dropped']} duplicated id values",
        f"{clean_report['duplicate_ids_dropped']} قيمة id مكررة (مفيش تكرار في الملف الحالي)")
    before_price = len(raw) - clean_report["duplicate_ids_dropped"]
    add("drop non-positive price", before_price, clean_report["rows_clean"],
        f"{clean_report['non_positive_price_dropped']} listings with price <= 0 (cannot be a nightly price)",
        f"{clean_report['non_positive_price_dropped']} عقار سعره صفر أو أقل، وده مش سعر ليلي منطقي")
    add("outliers", clean_report["rows_clean"], clean_report["rows_clean"],
        "none removed - the team rule forbids deleting an outlier just because it is large; "
        "outlier treatment is Malak's task (E02)",
        "مفيش صف اتشال: قاعدة التيم بتمنع حذف Outlier لمجرد إنه كبير، ومعالجتها مسؤولية Malak (تجربة E02)")
    add("missing values", clean_report["rows_clean"], clean_report["rows_clean"],
        "none removed - imputed inside the pipeline (median / most-frequent), so no row is lost",
        "مفيش صف اتشال: التعويض بيحصل جوه الـPipeline (median للأرقام و most frequent للنصوص)")
    add("grouped train/test split", clean_report["rows_clean"], split_report["rows_train"] + split_report["rows_test"],
        f"{split_report['rows_train']} train / {split_report['rows_test']} test, no host on both sides",
        f"{split_report['rows_train']:,} للتدريب و {split_report['rows_test']:,} للاختبار، ومفيش مضيف في الاتجاهين")
    add("rows entering each model (train)", split_report["rows_train"], split_report["rows_train"],
        "same rows for all three regression models",
        "نفس الصفوف للتلات موديلات، عشان المقارنة تبقى عادلة")
    add("rows used for the reported test metrics", split_report["rows_test"], split_report["rows_test"],
        "same test rows for all three regression models",
        "نفس صفوف الاختبار للتلات موديلات")

    audit = pd.DataFrame(rows)
    audit.to_csv(os.path.join(outdir, "tables", "data_audit.csv"), index=False)

    missingness = {
        column: int(raw[column].isna().sum())
        for column in (numeric + categorical)
        if column in raw.columns
    }
    payload = {
        "source_rows": int(len(raw)),
        "rows_used": int(clean_report["rows_clean"]),
        "rows_dropped_total": int(len(raw) - clean_report["rows_clean"]),
        "rows_dropped_pct": round((len(raw) - clean_report["rows_clean"]) / len(raw) * 100, 4),
        "steps": rows,
        "missing_values_per_input_column_in_source": missingness,
        "note_on_missing": "reviews_per_month and last_review are missing for the same "
                           f"{missingness.get('reviews_per_month', 0)} listings - those hosts never got a review. "
                           "They are kept: has_reviews = 0 carries that meaning, and the imputer fills the number.",
        "split": split_report,
        "cleaning": clean_report,
        "feature_contract": {"numeric": numeric, "categorical": categorical, "source": contract},
        "price_summary_after_cleaning": {
            "mean": round(float(clean[D.TARGET].mean()), 2),
            "median": round(float(clean[D.TARGET].median()), 2),
            "p95": round(float(clean[D.TARGET].quantile(0.95)), 2),
            "max": float(clean[D.TARGET].max()),
        },
    }
    with open(os.path.join(outdir, "data_audit.json"), "w", encoding="utf-8") as fh:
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
