import streamlit as st

from src.visualizations import (
    plot_median_price_by_group,
    plot_room_type_pie,
    plot_price_histogram,
    plot_price_box_by_room_type,
    plot_reviews_vs_price,
    plot_median_price_by_min_nights,
    plot_location_bubble,
    plot_cumulative_price_area
)


COLORS = [
    "#087E83",
    "#548AB4",
    "#D6A04D",
    "#14283F",
    "#91A7BA"
]


def render_chart(fig, style_chart, chart_type, key):

    fig = style_chart(fig)

    fig.update_layout(
        title=None,
        height=360,
        margin=dict(l=15, r=15, t=25, b=25)
    )

    if chart_type == "pie":

        fig.update_traces(
            marker=dict(colors=COLORS)
        )

    elif chart_type == "bubble":

        fig.update_layout(
            coloraxis_colorscale=[
                [0, "#D9F0EF"],
                [0.5, "#087E83"],
                [1, "#14283F"]
            ]
        )

    elif chart_type == "area":

        fig.update_traces(
            line_color=COLORS[0],
            fillcolor="rgba(8, 126, 131, 0.20)"
        )

    elif chart_type == "line":

        fig.update_traces(
            line_color=COLORS[0],
            marker_color=COLORS[0]
        )

    else:

        for index, trace in enumerate(fig.data):

            trace.marker.color = COLORS[
                index % len(COLORS)
            ]

    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key
    )


def render_market_analysis(df, style_chart):

    st.title("Market Analysis")

    st.caption(
        "Explore pricing patterns, property types, review activity "
        "and geographic trends across New York City."
    )

    st.subheader("Market Filters")

    col1, col2, col3 = st.columns(3)

    with col1:

        groups = sorted(
            df["neighbourhood_group"]
            .dropna()
            .unique()
            .tolist()
        )

        selected_groups = st.multiselect(
            "Neighbourhood Groups",
            options=groups,
            default=groups
        )

    with col2:

        room_types = sorted(
            df["room_type"]
            .dropna()
            .unique()
            .tolist()
        )

        selected_rooms = st.multiselect(
            "Room Types",
            options=room_types,
            default=room_types
        )

    with col3:

        max_price = st.slider(
            "Chart Price Limit ($)",
            min_value=100,
            max_value=2000,
            value=500,
            step=50
        )

    filtered_df = df[
        df["neighbourhood_group"].isin(selected_groups)
        &
        df["room_type"].isin(selected_rooms)
    ].copy()

    if filtered_df.empty:

        st.warning(
            "No listings match the selected filters."
        )

        return

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Matching Listings",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Median Price",
        f'${filtered_df["price"].median():,.0f}'
    )

    col3.metric(
        "Average Price",
        f'${filtered_df["price"].mean():,.0f}'
    )

    col4.metric(
        "Average Reviews",
        f'{filtered_df["number_of_reviews"].mean():.1f}'
    )

    market_tab, pricing_tab, activity_tab, location_tab = st.tabs([
        "Market Overview",
        "Pricing Patterns",
        "Booking & Reviews",
        "Geographic Analysis"
    ])

    with market_tab:

        left, right = st.columns([1.4, 1])

        with left:

            st.subheader("Median Price by Borough")

            render_chart(
                plot_median_price_by_group(filtered_df),
                style_chart,
                "bar",
                "eda_borough_price"
            )

        with right:

            st.subheader("Room Type Distribution")

            render_chart(
                plot_room_type_pie(filtered_df),
                style_chart,
                "pie",
                "eda_room_types"
            )

        st.subheader("Top Neighbourhoods by Listings")

        top_neighbourhoods = (
            filtered_df.groupby([
                "neighbourhood_group",
                "neighbourhood"
            ])
            .size()
            .reset_index(name="Listings")
            .sort_values("Listings", ascending=False)
            .head(10)
        )

        st.dataframe(
            top_neighbourhoods,
            use_container_width=True,
            hide_index=True
        )

    with pricing_tab:

        st.subheader("Nightly Price Distribution")

        render_chart(
            plot_price_histogram(
                filtered_df,
                max_price
            ),
            style_chart,
            "histogram",
            "eda_price_histogram"
        )

        st.caption(
            f"Only prices up to ${max_price} are displayed."
        )

        left, right = st.columns(2)

        with left:

            st.subheader("Price by Room Type")

            render_chart(
                plot_price_box_by_room_type(
                    filtered_df,
                    max_price
                ),
                style_chart,
                "box",
                "eda_price_box"
            )

        with right:

            st.subheader("Cumulative Price Distribution")

            render_chart(
                plot_cumulative_price_area(
                    filtered_df,
                    max_price
                ),
                style_chart,
                "area",
                "eda_cumulative_price"
            )

        st.caption(
            "The selected price limit only affects the displayed "
            "charts. It does not remove records from the dataset."
        )

    with activity_tab:

        st.subheader("Reviews and Nightly Price")

        render_chart(
            plot_reviews_vs_price(
                filtered_df,
                max_price
            ),
            style_chart,
            "scatter",
            "eda_reviews_price"
        )

        st.subheader("Minimum Booking Nights")

        render_chart(
            plot_median_price_by_min_nights(
                filtered_df
            ),
            style_chart,
            "line",
            "eda_minimum_nights"
        )

    with location_tab:

        st.subheader("Geographic Price Distribution")

        if (filtered_df["price"] <= max_price).any():

            render_chart(
                plot_location_bubble(
                    filtered_df,
                    max_price=max_price,
                    sample_size=5000
                ),
                style_chart,
                "bubble",
                "eda_geographic"
            )

            st.caption(
                "Each bubble represents a listing. Color indicates "
                "nightly price and bubble size indicates reviews."
            )

        else:

            st.warning(
                "No listings are within the selected chart price limit."
            )