import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import RESULTS_DIR
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


PREPROCESSING_DIR = RESULTS_DIR / "preprocessing"

COLORS = [
    "#087E83",
    "#548AB4",
    "#D6A04D",
    "#14283F",
    "#91A7BA"
]

EXPERIMENTS = {
    "E01 - Missing Values": {
        "file": "E01_missing_values.csv",
        "column": "method",
        "description": "Compare different missing-value imputation methods."
    },
    "E02 - Outlier Treatment": {
        "file": "E02_outliers.csv",
        "column": "method",
        "description": "Evaluate the impact of different outlier treatments."
    },
    "E03 - Feature Scaling": {
        "file": "E03_scaling.csv",
        "column": "scaling",
        "description": "Compare no scaling, standardization and min-max scaling."
    },
    "E04 - Feature Engineering": {
        "file": "E04_feature_engineering.csv",
        "column": "features",
        "description": "Evaluate original, engineered and selected features."
    },
    "E05 - PCA": {
        "file": "E05_pca.csv",
        "column": "setup",
        "description": "Compare model performance with and without PCA."
    }
}

METRIC_LABELS = {
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R² Score",
    "accuracy": "Accuracy",
    "f1": "F1-Score",
    "roc_auc": "ROC-AUC"
}


def read_result(filename):

    path = PREPROCESSING_DIR / filename

    if not path.exists():
        return None

    return pd.read_csv(path)


def render_experiment(
    data,
    category,
    style_chart,
    key
):

    metrics = [
        metric
        for metric in METRIC_LABELS
        if metric in data.columns
    ]

    if not metrics or category not in data.columns:

        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True
        )

        return

    metric = st.selectbox(
        "Evaluation Metric",
        metrics,
        format_func=lambda value: METRIC_LABELS[value],
        key=f"{key}_metric"
    )

    color_column = (
        "model"
        if "model" in data.columns
        else category
    )

    fig = px.bar(
        data,
        x=metric,
        y=category,
        color=color_column,
        orientation="h",
        barmode="group",
        color_discrete_sequence=COLORS,
        labels={
            metric: METRIC_LABELS[metric],
            category: "Experiment Setup"
        }
    )

    fig = style_chart(fig)

    fig.update_layout(
        height=450,
        showlegend="model" in data.columns,
        margin=dict(l=20, r=20, t=20, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key=f"{key}_chart"
    )

    if metric in ["rmse", "mae"]:

        st.caption(
            "Lower values indicate better predictive performance."
        )

    else:

        st.caption(
            "Higher values indicate better predictive performance."
        )

    st.subheader("Experiment Results")

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )
    
def render_dynamic_threshold(style_chart):

    st.subheader("Dynamic Decision Threshold")

    path = RESULTS_DIR / "classification" / "validation_probabilities.csv"

    if not path.exists():

        st.warning("Validation probabilities are not available.")
        return

    data = pd.read_csv(path)

    model = st.selectbox(
        "Classification Model",
        data["model"].unique()
    )

    selected = data[data["model"] == model]

    threshold = st.slider(
        "Decision Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01
    )

    actual = selected["actual_label"]

    predicted = (
        selected["above_budget_probability"] >= threshold
    ).astype(int)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{accuracy_score(actual, predicted):.2%}"
    )

    col2.metric(
        "Precision",
        f"{precision_score(actual, predicted, zero_division=0):.2%}"
    )

    col3.metric(
        "Recall",
        f"{recall_score(actual, predicted, zero_division=0):.2%}"
    )

    col4.metric(
        "F1-Score",
        f"{f1_score(actual, predicted, zero_division=0):.2%}"
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        x=["Within Budget", "Above Budget"],
        y=["Within Budget", "Above Budget"],
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Listings"
        },
        color_continuous_scale=[
            "#D9F0EF",
            "#087E83",
            "#14283F"
        ]
    )

    st.subheader("Confusion Matrix")

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.caption(
        "Results are calculated using labeled validation data."
    )


def render_preprocessing_experiments(style_chart):

    st.subheader("Preprocessing Experiments")

    experiment_name = st.selectbox(
        "Select Experiment",
        list(EXPERIMENTS.keys())
    )

    experiment = EXPERIMENTS[experiment_name]

    st.caption(experiment["description"])

    results = read_result(experiment["file"])

    if results is None:

        st.warning(
            "Experiment results are not available yet."
        )

    else:

        render_experiment(
            results,
            experiment["column"],
            style_chart,
            experiment_name
        )

    st.divider()

    st.subheader("Encoding Methods Comparison")

    encoding_files = [
        path
        for path in PREPROCESSING_DIR.glob("*.csv")
        if "encoding" in path.name.lower()
    ]

    if encoding_files:

        encoding_data = pd.read_csv(
            sorted(encoding_files)[0]
        )

        possible_columns = [
            "encoding",
            "method",
            "encoder",
            "strategy"
        ]

        encoding_column = next(
            (
                column
                for column in possible_columns
                if column in encoding_data.columns
            ),
            None
        )

        if encoding_column:

            render_experiment(
                encoding_data,
                encoding_column,
                style_chart,
                "encoding"
            )

        else:

            st.dataframe(
                encoding_data,
                use_container_width=True,
                hide_index=True
            )

    else:

        st.info(
            "Encoding comparison results are not available yet."
        )


def render_robustness_testing(style_chart):

    st.subheader("Model Robustness Testing")

    st.caption(
        "Evaluate model performance under different levels "
        "of missing values and numerical noise."
    )

    sources = {}

    if (PREPROCESSING_DIR / "robustness_saved.csv").exists():

        sources["Final Trained Models"] = (
            "robustness_saved.csv"
        )

    if (PREPROCESSING_DIR / "robustness_baseline.csv").exists():

        sources["Baseline Models"] = (
            "robustness_baseline.csv"
        )

    if not sources:

        st.warning(
            "Run the robustness experiment to generate results."
        )

        st.code(
            "python -m src.robustness baseline",
            language="bash"
        )

        return

    selected_source = st.selectbox(
        "Model Source",
        list(sources.keys())
    )

    data = read_result(
        sources[selected_source]
    )

    col1, col2 = st.columns(2)

    with col1:

        task = st.selectbox(
            "Machine Learning Task",
            data["task"].unique().tolist(),
            format_func=lambda value: value.title()
        )

    task_data = data[data["task"] == task]

    with col2:

        perturbation = st.selectbox(
            "Data Perturbation",
            task_data["perturbation"].unique().tolist()
        )

    filtered = task_data[
        task_data["perturbation"] == perturbation
    ].copy()

    metrics = (
        ["rmse", "mae", "r2"]
        if task == "regression"
        else ["accuracy", "f1", "roc_auc"]
    )

    metric = st.selectbox(
        "Performance Metric",
        [
            value
            for value in metrics
            if value in filtered.columns
        ],
        format_func=lambda value: METRIC_LABELS[value]
    )

    filtered["level_pct"] = (
        filtered["level"] * 100
    )

    filtered = filtered.sort_values("level_pct")

    x_label = (
        "Injected Missing Values (%)"
        if perturbation == "Missing values"
        else "Noise Standard Deviation (% of Feature Std)"
    )

    st.subheader("Performance Under Data Corruption")

    fig = px.line(
        filtered,
        x="level_pct",
        y=metric,
        color="model",
        markers=True,
        color_discrete_sequence=COLORS,
        labels={
            "level_pct": x_label,
            metric: METRIC_LABELS[metric],
            "model": "Model"
        }
    )

    fig = style_chart(fig)

    fig.update_layout(
        showlegend=True,
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="robustness_performance"
    )

    st.subheader("Relative Performance Change")

    change_fig = px.line(
        filtered,
        x="level_pct",
        y="main_metric_change_pct",
        color="model",
        markers=True,
        color_discrete_sequence=COLORS,
        labels={
            "level_pct": x_label,
            "main_metric_change_pct": "Relative Change (%)"
        }
    )

    change_fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#64748B"
    )

    change_fig = style_chart(change_fig)

    change_fig.update_layout(
        showlegend=True,
        height=400
    )

    st.plotly_chart(
        change_fig,
        use_container_width=True,
        key="robustness_change"
    )

    if task == "regression":

        st.caption(
            "Relative change is measured using RMSE. "
            "A positive change indicates an increase in prediction error."
        )

    else:

        st.caption(
            "Relative change is measured using F1-Score. "
            "A negative change indicates reduced classification performance."
        )

    st.subheader("Robustness Results")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )


def render_experiments_dashboard(style_chart):

    st.title("Experimental Analysis")

    preprocessing_tab, robustness_tab, threshold_tab = st.tabs([
        "Preprocessing Experiments",
        "Robustness Testing",
        "Dynamic Threshold"
    ])

    with preprocessing_tab:

        render_preprocessing_experiments(style_chart)

    with robustness_tab:

        render_robustness_testing(style_chart)

    with threshold_tab:

        render_dynamic_threshold(style_chart)