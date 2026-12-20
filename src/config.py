from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

DATASET_PATH = DATA_DIR / "raw" / "AB_NYC_2019.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

CATEGORICAL_FEATURES = [
    "neighbourhood_group",
    "neighbourhood",
    "room_type"
]

NUMERICAL_FEATURES = [
    "latitude",
    "longitude",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365"
]

FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

REGRESSION_TARGET = "price"
CLASSIFICATION_TARGET = "price_category"

BUDGET_LIMIT = 150

CLASS_LABELS = {
    0: "Within Budget",
    1: "Above Budget"
}

REGRESSION_MODELS = {
    "Linear Regression": MODELS_DIR / "regression" / "linear_regression.joblib",
    "Decision Tree": MODELS_DIR / "regression" / "decision_tree_regressor.joblib",
    "AdaBoost": MODELS_DIR / "regression" / "adaboost_regressor.joblib"
}

CLASSIFICATION_MODELS = {
    "Logistic Regression": MODELS_DIR / "classification" / "logistic_regression.joblib",
    "Decision Tree": MODELS_DIR / "classification" / "decision_tree_classifier.joblib",
    "AdaBoost": MODELS_DIR / "classification" / "adaboost_classifier.joblib"
}

CLUSTERING_MODELS = {
    "K-Means Random": MODELS_DIR / "clustering" / "kmeans_random.joblib",
    "K-Means++": MODELS_DIR / "clustering" / "kmeans_plus.joblib"
}