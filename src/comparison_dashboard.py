"""Read and compare saved evaluation results without recomputing models."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import RESULTS_DIR


def _csv(path):
    return pd.read_csv(path) if path.exists() else None


def render_model_comparison(style_chart):
    st.title("Model Comparison")
    regression, classification, clustering = st.tabs(
        ["Regression", "Classification", "Clustering"]
    )
    with regression:
        folder = RESULTS_DIR / "regression"
        table = _csv(folder / "tables" / "metrics_comparison.csv")

        if table is None or table.empty:
            table = _csv(folder / "metrics_comparison.csv")
        if table is None:
            st.info("Regression results will appear here when training finishes.")
        else:
            st.caption("Metrics are from the independent test set; grouped CV columns are validation results.")
            st.dataframe(table, use_container_width=True, hide_index=True)
            numeric = [c for c in ("MAE", "RMSE", "R2", "training_time_s", "inference_time_per_1k_rows_ms", "model_size_kb") if c in table]
            if numeric:
                metric = st.selectbox("Metric", numeric, key="regression_comparison_metric")
                st.plotly_chart(style_chart(px.bar(table, x="model", y=metric, color="model")), use_container_width=True)
            selection_path = folder / "model_selection.json"
            if selection_path.exists():
                selected = json.loads(selection_path.read_text(encoding="utf-8"))
                st.subheader("Automatic model selection")
                st.write(f"Selected: **{selected['selected_display_name']}**")
                st.caption(f"Criterion: {selected['criterion']}")
                st.dataframe(pd.DataFrame(selected["all_candidates"]), use_container_width=True, hide_index=True)
            for name in ("E06_default_vs_tuned.csv", "E07_decision_tree_vs_adaboost.csv"):
                result = _csv(folder / name)
                if result is not None:
                    st.subheader(name.removesuffix(".csv").replace("_", " "))
                    st.dataframe(result, use_container_width=True, hide_index=True)
    with classification:
        folder = RESULTS_DIR / "classification"
        for path in (folder / "metrics.csv", folder / "E06_default_vs_tuned.csv", folder / "E07_decision_tree_vs_adaboost.csv"):
            result = _csv(path)
            if result is not None:
                st.subheader(path.stem.replace("_", " ").title())
                st.dataframe(result, use_container_width=True, hide_index=True)
                if path.name == "metrics.csv":
                    metric = next((c for c in ("f1", "f1_score", "accuracy", "roc_auc") if c in result), None)
                    if metric and "model" in result:
                        st.plotly_chart(style_chart(px.bar(result, x="model", y=metric, color="model")), use_container_width=True)
        st.caption("Classification results use saved evaluation outputs; validation and test columns retain their source labels.")
    with clustering:
        path = RESULTS_DIR / "clustering" / "metrics.csv"
        result = _csv(path)
        if result is None:
            st.info("Clustering results are not available.")
        else:
            st.caption("Train and test clustering metrics are shown separately.")
            st.dataframe(result, use_container_width=True, hide_index=True)
            metric = st.selectbox("Metric", [c for c in ("silhouette", "test_silhouette", "davies_bouldin", "test_davies_bouldin") if c in result], key="cluster_comparison_metric")
            st.plotly_chart(style_chart(px.bar(result, x="model", y=metric, color="model")), use_container_width=True)
