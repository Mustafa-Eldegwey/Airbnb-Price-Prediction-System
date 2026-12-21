from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DATASET_PATH, FEATURES, BUDGET_LIMIT
from src.ui import (
    render_manual_prediction,
    render_batch_prediction
)
from src.eda_dashboard import render_market_analysis
from src.clustering_dashboard import render_clustering_dashboard
from src.experiments_dashboard import render_experiments_dashboard
from src.comparison_dashboard import render_model_comparison

st.set_page_config(
    page_title="StayScope | Airbnb Analytics",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

css_path = BASE_DIR / "assets" / "style.css"

st.markdown(
    f"<style>{css_path.read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True
)

COLORS = [
    "#087E83",
    "#548AB4",
    "#D6A04D",
    "#14283F",
    "#91A7BA"
]


@st.cache_data
def load_data():
    return pd.read_csv(DATASET_PATH)


def style_chart(fig):
    fig.update_layout(
        font=dict(
            family="Arial",
            color="#64748B",
            size=12
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=15, r=15, t=20, b=20),
        showlegend=False,
        height=350
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#E2E8F0"
    )

    fig.update_yaxes(
        gridcolor="#E2E8F0"
    )

    return fig


if not DATASET_PATH.exists():
    st.error("Dataset file not found.")
    st.stop()


df = load_data()

positive_prices = df.loc[df["price"] > 0, "price"]


with st.sidebar:

    st.markdown(
        '<div class="brand-name">StayScope</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-description">Rental Market Intelligence</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Dataset",
            "Market Analysis",
            "Price Prediction",
            "Price Classification",
            "Property Segmentation",
            "Model Comparison",
            "Batch Prediction",
            "Experiments"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("DATA SOURCE")
    st.write("NYC Airbnb Open Data")
    st.caption("Historical dataset · 2019")


if page == "Overview":

    st.title("Market Overview")

    st.markdown(
        '<div class="page-description">'
        'Explore rental prices, property characteristics and market '
        'patterns across New York City.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Listings",
        f"{len(df):,}"
    )

    col2.metric(
        "Average Nightly Price",
        f"${positive_prices.mean():,.0f}"
    )

    col3.metric(
        "Median Nightly Price",
        f"${positive_prices.median():,.0f}"
    )

    col4.metric(
        "Neighbourhoods",
        df["neighbourhood"].nunique()
    )

    st.write("")

    left, right = st.columns([1.5, 1])

    with left:

        st.subheader("Listings by Borough")

        boroughs = (
            df["neighbourhood_group"]
            .value_counts()
            .rename_axis("borough")
            .reset_index(name="listings")
        )

        fig = px.bar(
            boroughs,
            x="borough",
            y="listings",
            color_discrete_sequence=[COLORS[0]]
        )

        fig.update_traces(
            marker_line_width=0
        )

        fig.update_layout(
            xaxis_title=None,
            yaxis_title="Number of Listings"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.subheader("Room Type Distribution")

        room_types = (
            df["room_type"]
            .value_counts()
            .rename_axis("room_type")
            .reset_index(name="listings")
        )

        fig = px.pie(
            room_types,
            names="room_type",
            values="listings",
            hole=0.65,
            color_discrete_sequence=COLORS
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent"
        )

        fig = style_chart(fig)

        fig.update_layout(
            showlegend=True,
            legend=dict(
                orientation="h",
                y=-0.1
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Nightly Price Distribution")

    upper_limit = positive_prices.quantile(0.95)

    displayed_prices = positive_prices[
        positive_prices <= upper_limit
    ]

    fig = px.histogram(
        displayed_prices,
        nbins=50,
        color_discrete_sequence=[COLORS[1]]
    )

    fig.update_layout(
        xaxis_title="Nightly Price (USD)",
        yaxis_title="Number of Listings"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.caption(
        "The price chart displays positive prices up to the "
        "95th percentile for readability."
    )


elif page == "Dataset":

    st.title("Dataset Explorer")

    st.caption(
        "Explore the original dataset and inspect its data quality."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Records", f"{df.shape[0]:,}")
    col2.metric("Features", df.shape[1])
    col3.metric("Missing Values", f"{df.isna().sum().sum():,}")

    preview_tab, statistics_tab, quality_tab = st.tabs([
        "Data Preview",
        "Statistics",
        "Data Quality"
    ])

    with preview_tab:

        borough = st.selectbox(
            "Neighbourhood Group",
            ["All"] + sorted(
                df["neighbourhood_group"].dropna().unique().tolist()
            )
        )

        filtered_df = df

        if borough != "All":
            filtered_df = df[
                df["neighbourhood_group"] == borough
            ]

        st.dataframe(
            filtered_df[FEATURES + ["price"]],
            use_container_width=True,
            hide_index=True
        )

    with statistics_tab:

        st.dataframe(
            df.describe().round(2),
            use_container_width=True
        )

    with quality_tab:

        quality = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Missing (%)": (
                df.isna().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            quality,
            use_container_width=True,
            hide_index=True
        )


elif page == "Price Prediction":

    render_manual_prediction(df, "regression")


elif page == "Price Classification":

    render_manual_prediction(df, "classification")


elif page == "Property Segmentation":

    render_clustering_dashboard(df, style_chart)


elif page == "Batch Prediction":

    render_batch_prediction(df)


elif page == "Market Analysis":

    render_market_analysis(df, style_chart)


elif page == "Experiments":

    render_experiments_dashboard(style_chart)

elif page == "Model Comparison":

    render_model_comparison(style_chart)

else:

    st.title(page)

    st.info(
        "This module is currently being developed "
        "and will be connected to the evaluated models."
    )

