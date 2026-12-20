import pandas as pd
import plotly.express as px


def plot_median_price_by_group(df):
    """Bar Chart: median price by neighbourhood group."""
    data = (df.groupby("neighbourhood_group")["price"]
              .median()
              .sort_values(ascending=False)
              .reset_index())
    fig = px.bar(
        data,
        x="neighbourhood_group",
        y="price",
        text="price",
        color="neighbourhood_group",
        title="Median Price by Neighbourhood Group",
        labels={"neighbourhood_group": "Neighbourhood Group",
                "price": "Median Price ($)"},
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_room_type_pie(df):
    """Pie Chart: room type distribution."""
    counts = df["room_type"].value_counts().reset_index()
    counts.columns = ["room_type", "listings"]
    fig = px.pie(
        counts,
        names="room_type",
        values="listings",
        title="Room Type Distribution",
    )
    fig.update_traces(textinfo="percent+label")
    return fig


def plot_price_histogram(df, max_price=500):
    """Histogram: price distribution."""
    fig = px.histogram(
        df[df["price"] <= max_price],
        x="price",
        nbins=50,
        title=f"Distribution of Airbnb Prices (price ≤ ${max_price})",
        labels={"price": "Price ($)"},
    )
    fig.update_layout(yaxis_title="Number of Listings")
    return fig


def plot_price_box_by_room_type(df, max_price=500):
    """Box Plot: price distribution by room type."""
    fig = px.box(
        df[df["price"] <= max_price],
        x="room_type",
        y="price",
        color="room_type",
        title=f"Price Distribution by Room Type (price ≤ ${max_price})",
        labels={"room_type": "Room Type", "price": "Price ($)"},
    )
    fig.update_layout(showlegend=False)
    return fig


def plot_reviews_vs_price(df, max_price=500):
    """Scatter Plot: number of reviews vs price."""
    fig = px.scatter(
        df[df["price"] <= max_price],
        x="number_of_reviews",
        y="price",
        opacity=0.3,
        title=f"Number of Reviews vs Price (price ≤ ${max_price})",
        labels={"number_of_reviews": "Number of Reviews",
                "price": "Price ($)"},
    )
    return fig


def plot_median_price_by_min_nights(df):
    """Line Chart: median price across minimum-night categories."""
    bins = [0, 1, 2, 3, 7, 14, 30, 1500]
    labels = ["1", "2", "3", "4-7", "8-14", "15-30", "30+"]
    temp = df.copy()
    temp["min_nights_cat"] = pd.cut(temp["minimum_nights"],
                                    bins=bins, labels=labels)
    data = (temp.groupby("min_nights_cat", observed=True)["price"]
                .median()
                .reset_index())
    fig = px.line(
        data,
        x="min_nights_cat",
        y="price",
        markers=True,
        title="Median Price by Minimum Nights Category",
        labels={"min_nights_cat": "Minimum Nights",
                "price": "Median Price ($)"},
    )
    return fig


def plot_location_bubble(df, max_price=500, sample_size=5000):
    """Bubble Chart: location, price and reviews."""
    data = df[df["price"] <= max_price]
    data = data.sample(min(sample_size, len(data)), random_state=42)
    fig = px.scatter(
        data,
        x="longitude",
        y="latitude",
        size="number_of_reviews",
        color="price",
        color_continuous_scale="Viridis",
        opacity=0.6,
        size_max=15,
        title=f"Listings Location, Price and Reviews (sample of {len(data):,}, price ≤ ${max_price})",
        labels={"longitude": "Longitude", "latitude": "Latitude",
                "price": "Price ($)", "number_of_reviews": "Reviews"},
    )
    return fig


def plot_cumulative_price_area(df, max_price=500):
    """Area Chart: cumulative distribution of listings by price."""
    prices = df[df["price"] <= max_price]["price"].value_counts().sort_index()
    cum = (prices.cumsum() / len(df) * 100).reset_index()
    cum.columns = ["price", "cumulative_pct"]
    fig = px.area(
        cum,
        x="price",
        y="cumulative_pct",
        title=f"Cumulative Distribution of Listings by Price (price ≤ ${max_price})",
        labels={"price": "Price ($)",
                "cumulative_pct": "Cumulative % of Listings"},
    )
    return fig