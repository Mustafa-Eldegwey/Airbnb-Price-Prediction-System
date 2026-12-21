# StayScope: Airbnb Price Prediction System

An end-to-end data science project for analyzing New York City Airbnb listings, estimating nightly prices, classifying listings against a $150 budget threshold, and segmenting properties.

## Dataset and license

The project uses the AB_NYC_2019 dataset (`data/raw/AB_NYC_2019.csv`), sourced from [Inside Airbnb](https://insideairbnb.com/get-the-data/). Review the source dataset's terms before redistribution. If the CSV is absent, download the New York City 2019 listings file from Inside Airbnb and place it at that path.

## Objectives and methods

- Regression: predict nightly price in USD with Linear Regression, Decision Tree, and AdaBoost.
- Classification: classify listings as within budget or above budget using Logistic Regression, Decision Tree, and AdaBoost.
- Clustering: analyze listing segments with K-Means random initialization, K-Means++, and hierarchical analysis.
- Shared preprocessing includes cleaning, grouped host-aware splits, imputation, encoding, and feature preparation. Model selection uses training-only grouped cross-validation; the independent test set is for final evaluation.

## Technologies

Python, pandas, NumPy, scikit-learn, joblib, Matplotlib, Plotly, Streamlit, and pytest.

## Install and run

Use Python 3.10 or newer. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Training

From the repository root, train regression with the shared pipeline and full tuning:

```powershell
.\.venv\Scripts\python.exe -m src.train_regression
```

Classification and clustering training scripts are `src/train_classification.py` and `src/train_clustering.py`. Training outputs and evaluation tables are written under `results/`; saved models are under `models/`. Avoid using the independent test split for tuning.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

## Structure

- `app.py`, `src/*dashboard.py`: StayScope Streamlit interface
- `src/data.py`, `src/preprocessing.py`, `src/features.py`: shared data pipeline
- `src/train_*.py`, `src/predict.py`, `src/robustness.py`: training and inference workflows
- `data/raw/`: source data
- `models/`: serialized fitted models
- `results/`: evaluation tables, experiments, and figures
- `notebooks/`: project analysis notebooks
- `tests/`: validation and model integration tests

## Limitations

The data represents a historical NYC snapshot from 2019 and may not reflect current prices or regulations. Price distributions are skewed and listings are not independent; grouped host splits reduce leakage but do not remove geographic or temporal bias. Predictions are estimates, not appraisals. Hierarchical clustering is analysis only and is not used for new-record prediction.

## Team contributions

- Mostafa Eldegwii — Team Leader, Deployment & Integration
- Malak Samy — Data Preprocessing & Robustness Testing
- Shrouq Hany — EDA & Data Visualization
- Shahd Abdelaziz — Regression & Automatic Model Selection
- Marwa Lotfy — Classification & Dynamic Threshold
- Nardin Shokry — Clustering
