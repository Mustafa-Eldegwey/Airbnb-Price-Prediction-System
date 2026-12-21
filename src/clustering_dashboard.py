import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import RESULTS_DIR
from src.ui import render_manual_prediction


CLUSTER_DIR = RESULTS_DIR / "clustering"

COLORS = [
    "#087E83",
    "#548AB4",
    "#D6A04D",
    "#14283F",
    "#91A7BA",
    "#6B8E7B"
]


def show_image(filename):

    path = CLUSTER_DIR / filename

    if path.exists():
        st.image(
            str(path),
            use_container_width=True
        )


def render_clustering_dashboard(df, style_chart):

    st.title("Property Segmentation")

    st.caption(
        "Discover and analyze groups of Airbnb properties "
        "with similar characteristics."
    )

    prediction_tab, profiles_tab, evaluation_tab = st.tabs([
        "Assign Cluster",
        "Cluster Profiles",
        "Evaluation & Experiments"
    ])

    with prediction_tab:

        render_manual_prediction(
            df,
            "clustering",
            show_title=False
        )

    with profiles_tab:

        selected_model = st.session_state.get(
            "clustering_model",
            "K-Means++"
        )

        filename = (
            "cluster_profiles_random.csv"
            if selected_model == "K-Means Random"
            else "cluster_profiles.csv"
        )

        profiles_path = CLUSTER_DIR / filename

        st.caption(f"Model: {selected_model}")

        if not profiles_path.exists():

            st.warning("Cluster profiles are not available.")

        else:

            profiles = pd.read_csv(profiles_path)

            st.subheader("Property Segments")

            col1, col2 = st.columns(2)

            col1.metric(
                "Total Clusters",
                profiles["cluster"].nunique()
            )

            col2.metric(
                "Profiled Listings",
                f'{profiles["size"].sum():,}'
            )

            chart_data = profiles.copy()

            chart_data["cluster_label"] = (
                "Cluster " +
                chart_data["cluster"].astype(str)
            )

            fig = px.bar(
                chart_data,
                x="cluster_label",
                y="size",
                color="cluster_label",
                text="size",
                hover_data=["name", "size_pct"],
                color_discrete_sequence=COLORS,
                labels={
                    "cluster_label": "Cluster",
                    "size": "Number of Listings"
                }
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            selected_cluster = st.selectbox(
                "Explore Cluster",
                profiles["cluster"].tolist(),
                format_func=lambda cluster: (
                    f"Cluster {cluster} - "
                    f"{profiles.loc[profiles['cluster'] == cluster, 'name'].iloc[0]}"
                )
            )

            profile = profiles[
                profiles["cluster"] == selected_cluster
            ].iloc[0]

            st.divider()

            st.subheader(profile["name"])

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Listings",
                f'{profile["size"]:,}'
            )

            col2.metric(
                "Market Share",
                f'{profile["size_pct"]:.2f}%'
            )

            col3.metric(
                "Median Nightly Price",
                f'${profile["median_price_post_hoc"]:.0f}'
            )

            col4.metric(
                "Average Reviews",
                f'{profile["avg_number_of_reviews"]:.1f}'
            )

            left, right = st.columns(2)

            with left:

                st.markdown("#### Location & Property")

                st.write(
                    f'**Dominant Borough:** {profile["top_borough"]}'
                )

                st.write(
                    f'**Borough Share:** {profile["top_borough_pct"]:.1f}%'
                )

                st.write(
                    f'**Dominant Room Type:** {profile["top_room_type"]}'
                )

                st.write(
                    f'**Room Type Share:** {profile["top_room_type_pct"]:.1f}%'
                )

                st.write(
                    f'**Average Distance to Center:** '
                    f'{profile["avg_distance_to_center_km"]:.2f} km'
                )

            with right:

                st.markdown("#### Booking & Host Activity")

                st.write(
                    f'**Average Availability:** '
                    f'{profile["avg_availability_365"]:.0f} days'
                )

                st.write(
                    f'**Median Minimum Nights:** '
                    f'{profile["median_minimum_nights"]:.0f}'
                )

                st.write(
                    f'**Long-Stay Listings:** '
                    f'{profile["pct_long_stay"]:.1f}%'
                )

                st.write(
                    f'**Multi-Listing Hosts:** '
                    f'{profile["pct_multi_listing_host"]:.1f}%'
                )

                st.write(
                    f'**Listings Without Reviews:** '
                    f'{profile["pct_without_reviews"]:.1f}%'
                )

            st.caption(
                "Median price is reported after clustering "
                "and was not used as a clustering input."
            )

            st.divider()

            if selected_model == "K-Means++":

                st.subheader("Cluster Profile Heatmap")

                show_image("cluster_profiles_heatmap.png")

                st.subheader("Cluster Distribution in PCA Space")

                show_image("pca_clusters.png")

            st.subheader("Complete Cluster Profiles")

            st.dataframe(
                profiles,
                use_container_width=True,
                hide_index=True
            )

    with evaluation_tab:

        st.subheader("Clustering Model Evaluation")

        metrics_path = CLUSTER_DIR / "metrics.csv"

        if metrics_path.exists():

            metrics = pd.read_csv(metrics_path)

            st.dataframe(
                metrics,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Hierarchical results are based on a "
                "4,000-listing sample. Refer to E09 for "
                "a comparison on comparable data."
            )

        st.divider()

        st.subheader("E08 — Random vs K-Means++")

        e08_path = (
            CLUSTER_DIR /
            "E08_random_vs_kmeanspp.csv"
        )

        if e08_path.exists():

            e08 = pd.read_csv(e08_path)

            metric = st.selectbox(
                "Evaluation Metric",
                [
                    "inertia_mean",
                    "n_iter_mean",
                    "silhouette_mean",
                    "davies_bouldin_mean",
                    "calinski_harabasz_mean",
                    "train_time_s_mean"
                ],
                key="e08_metric"
            )

            std_column = metric.replace(
                "_mean",
                "_std"
            )

            fig = px.bar(
                e08,
                x="init",
                y=metric,
                color="init",
                error_y=std_column,
                color_discrete_sequence=COLORS,
                labels={
                    "init": "Initialization Method"
                }
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            st.dataframe(
                e08,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("E09 — K-Means++ vs Hierarchical")

        e09_path = (
            CLUSTER_DIR /
            "E09_kmeanspp_vs_hierarchical.csv"
        )

        if e09_path.exists():

            e09 = pd.read_csv(e09_path)

            e09["algorithm"] = e09.apply(
                lambda row: (
                    row["method"]
                    if row["method"] == "K-Means++"
                    else f'Hierarchical ({row["linkage"]})'
                ),
                axis=1
            )

            metric = st.selectbox(
                "Comparison Metric",
                [
                    "silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "train_time_s",
                    "smallest_cluster_pct"
                ],
                key="e09_metric"
            )

            fig = px.bar(
                e09,
                x="algorithm",
                y=metric,
                color="algorithm",
                color_discrete_sequence=COLORS,
                labels={
                    "algorithm": "Clustering Algorithm"
                }
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            st.dataframe(
                e09,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Optimal Number of Clusters")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Elbow Method")

            show_image("elbow_curve.png")

        with col2:

            st.markdown("#### Silhouette Analysis")

            show_image("silhouette_analysis.png")

        st.subheader("Hierarchical Clustering Dendrogram")

        show_image("dendrogram_ward.png")