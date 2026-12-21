import pandas as pd
import streamlit as st

from src.config import FEATURES, BUDGET_LIMIT

from src.predict import (
    MODEL_REGISTRY,
    get_available_models,
    predict_price,
    classify_price,
    predict_cluster
)


TASK_TITLES = {
    "regression": "Price Prediction",
    "classification": "Price Classification",
    "clustering": "Property Segmentation"
}


PREDICTION_FUNCTIONS = {
    "regression": predict_price,
    "classification": classify_price,
    "clustering": predict_cluster
}


def select_model(task, key):

    available_models = get_available_models(task)

    configured_models = list(
        MODEL_REGISTRY[task].keys()
    )

    model = st.selectbox(
        "Machine Learning Model",
        available_models or configured_models,
        key=key
    )

    if not available_models:
        st.warning(
            "Trained models are not available yet."
        )

    return model, bool(available_models)


def render_manual_prediction(df, task, show_title=True):

    if show_title:
        st.title(TASK_TITLES[task])

    st.caption(
        "Enter property details to generate a prediction "
        "using a trained machine learning model."
    )

    model_name, model_ready = select_model(
        task,
        f"{task}_model"
    )

    st.divider()

    st.subheader("Property Location")

    col1, col2 = st.columns(2)

    with col1:

        borough = st.selectbox(
            "Neighbourhood Group",
            sorted(
                df["neighbourhood_group"]
                .dropna()
                .unique()
                .tolist()
            ),
            key=f"{task}_borough"
        )

    borough_df = df[
        df["neighbourhood_group"] == borough
    ]

    with col2:

        neighbourhood = st.selectbox(
            "Neighbourhood",
            sorted(
                borough_df["neighbourhood"]
                .dropna()
                .unique()
                .tolist()
            ),
            key=f"{task}_neighbourhood"
        )

    location_data = borough_df[
        borough_df["neighbourhood"] == neighbourhood
    ]

    default_latitude = float(
        location_data["latitude"].median()
    )

    default_longitude = float(
        location_data["longitude"].median()
    )

    with st.form(f"{task}_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=default_latitude,
                format="%.5f",
                key=f"{task}_{borough}_{neighbourhood}_lat"
            )

        with col2:

            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=default_longitude,
                format="%.5f",
                key=f"{task}_{borough}_{neighbourhood}_lon"
            )

        st.subheader("Property Details")

        col1, col2 = st.columns(2)

        with col1:

            room_type = st.selectbox(
                "Room Type",
                sorted(
                    df["room_type"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

            minimum_nights = st.number_input(
                "Minimum Booking Nights",
                min_value=1,
                value=2,
                step=1
            )

            availability = st.number_input(
                "Annual Availability",
                min_value=0,
                max_value=365,
                value=180,
                step=1
            )

        with col2:

            number_of_reviews = st.number_input(
                "Number of Reviews",
                min_value=0,
                value=10,
                step=1
            )

            reviews_per_month = st.number_input(
                "Reviews per Month",
                min_value=0.0,
                value=None,
                step=0.1
            )

            host_listings = st.number_input(
                "Host Listings Count",
                min_value=1,
                value=1,
                step=1
            )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True,
            disabled=not model_ready
        )

    if submitted:

        input_data = pd.DataFrame([{
            "neighbourhood_group": borough,
            "neighbourhood": neighbourhood,
            "room_type": room_type,
            "latitude": latitude,
            "longitude": longitude,
            "minimum_nights": minimum_nights,
            "number_of_reviews": number_of_reviews,
            "reviews_per_month": reviews_per_month,
            "calculated_host_listings_count": host_listings,
            "availability_365": availability
        }])

        try:

            with st.spinner("Generating prediction..."):

                result = PREDICTION_FUNCTIONS[task](
                    input_data,
                    model_name
                )

            st.divider()

            st.subheader("Prediction Result")

            st.caption(f"Model: {model_name}")

            if task == "regression":

                price = result["predicted_price"].iloc[0]

                st.metric(
                    "Estimated Nightly Price",
                    f"${price:,.2f}"
                )

                if price <= 0:
                    st.warning(
                        "The model returned an unrealistic price. "
                        "Review the input and model limitations."
                    )

            elif task == "classification":

                row = result.iloc[0]

                st.metric(
                    "Budget Classification",
                    row["classification"]
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    f"Within ${BUDGET_LIMIT} Budget",
                    f'{row["within_budget_probability"]:.1%}'
                )

                col2.metric(
                    "Above Budget",
                    f'{row["above_budget_probability"]:.1%}'
                )

                st.progress(
                    float(row["within_budget_probability"]),
                    text="Within Budget Probability"
                )

                st.progress(
                    float(row["above_budget_probability"]),
                    text="Above Budget Probability"
                )
            elif task == "clustering":

                st.metric(
                    "Assigned Cluster",
                    str(result["cluster"].iloc[0])
                )

                st.subheader(
                    result["cluster_name"].iloc[0]
                )

        except Exception as error:

            st.error(str(error))

def render_batch_prediction(df):

    st.title("Batch Prediction")

    st.caption(
        "Upload a CSV file to generate predictions "
        "for multiple properties."
    )

    task_options = {
        "Price Prediction": "regression",
        "Price Classification": "classification",
        "Property Segmentation": "clustering"
    }

    selected_task = st.selectbox(
        "Prediction Task",
        list(task_options.keys())
    )

    task = task_options[selected_task]

    model_name, model_ready = select_model(
        task,
        f"batch_{task}_model"
    )

    st.divider()

    sample_data = df[FEATURES].head(5)

    st.download_button(
        "Download Sample CSV",
        data=sample_data.to_csv(index=False),
        file_name="airbnb_sample.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Property Records",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_file.seek(0)

            input_data = pd.read_csv(uploaded_file)

            st.subheader("File Preview")

            st.dataframe(
                input_data.head(20),
                use_container_width=True,
                hide_index=True
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Uploaded Records",
                len(input_data)
            )

            col2.metric(
                "Columns",
                len(input_data.columns)
            )

            if st.button(
                "Run Batch Prediction",
                use_container_width=True,
                disabled=not model_ready
            ):

                with st.spinner("Processing records..."):

                    predictions = PREDICTION_FUNCTIONS[task](
                        input_data,
                        model_name
                    )

                    output = input_data.reset_index(
                        drop=True
                    ).copy()

                    for column in predictions.columns:
                        output[f"result_{column}"] = (
                            predictions[column].values
                        )

                st.success(
                    f"Successfully processed {len(output)} records."
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    output,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Export Prediction Results",
                    data=output.to_csv(index=False),
                    file_name="airbnb_predictions.csv",
                    mime="text/csv"
                )

        except Exception as error:

            st.error(str(error))