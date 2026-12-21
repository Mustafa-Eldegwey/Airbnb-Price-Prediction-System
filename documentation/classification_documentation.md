# Airbnb Price Classification — Documentation

## Objective
The classification component predicts whether an Airbnb listing is within a $150 budget or above it.

## Target
`price_category = 0` when `price <= 150`; `price_category = 1` when `price > 150`.

## Data preparation
The workflow removes duplicate records, excludes listings with non-positive prices, drops `id`, `name`, `host_name`, and `last_review`, and creates the binary target. `GroupShuffleSplit` uses `host_id` to separate hosts between training and test partitions. A second group-based split creates the validation subset from the training partition.

## Feature engineering
`FeatureEngineer` creates:
- `distance_to_center_km`: Haversine distance from listing coordinates to the configured reference point.
- `is_long_stay`: whether `minimum_nights >= 30`.
- `has_reviews`: whether `number_of_reviews > 0`.
- `is_multi_listing_host`: whether `calculated_host_listings_count > 1`.

## Preprocessing
The pipeline imputes `reviews_per_month` with zero and scales it. Other numerical and engineered features use median imputation and standard scaling. Categorical features use most-frequent imputation followed by one-hot encoding with unknown categories ignored.

## Models
The evaluated classifiers are Logistic Regression, Decision Tree, and AdaBoost. Five-fold `StratifiedGroupKFold` cross-validation is used on the training subset, with host groups preserved. The cross-validation reports accuracy, precision, recall, and F1-score.

## Threshold tuning
The training workflow evaluates candidate thresholds from 0.10 through 0.90 in increments of 0.01. It selects the threshold with the highest validation F1-score. Final test metrics are then calculated using the selected threshold. ROC-AUC uses probability scores and is not dependent on the chosen threshold.

## Evaluation
Reported metrics include accuracy, precision, recall, specificity, F1-score, ROC-AUC, confusion-matrix counts, cross-validation time, final training time, inference time, inference milliseconds per sample, and serialized model size.

Specificity is calculated as `TN / (TN + FP)`. The confusion matrices and ROC curves are saved as PNG files.

## Class imbalance
The observed split distribution is approximately 70% Within Budget and 30% Above Budget. The current experiment retains the natural distribution and does not apply SMOTE or oversampling. It evaluates minority-class behavior using recall, F1-score, specificity, and ROC-AUC. Class weighting or resampling may be evaluated in future work if further improvement is required.

## Experiments
- **E06:** compares default threshold 0.50 with the validation-selected threshold for each model.
- **E07:** compares Decision Tree and AdaBoost across accuracy, precision, recall, specificity, F1-score, and ROC-AUC.

## Reproducibility
From the repository root, run:

```bash
python -m src.train_classification
```

The experiment outputs are saved in `results/classification/`, and serialized model pipelines are saved in `models/classification/`.

The notebook `notebooks/06_classification.ipynb` loads and analyzes the saved outputs; it does not retrain the models.
