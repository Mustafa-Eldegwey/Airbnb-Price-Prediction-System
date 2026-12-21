"""Clustering part of the Airbnb Price Prediction System (Nardin).

Run from the project root:
    python -m src.train_clustering

Outputs
    models/clustering/kmeans_random.joblib   (Pipeline: preprocessing + K-Means, Random init)
    models/clustering/kmeans_plus.joblib     (Pipeline: preprocessing + K-Means++)
    models/clustering/cluster_names.json     (K-Means++ cluster id -> readable name, for the app)
    models/clustering/cluster_names_random.json  (K-Means Random cluster id -> name; the ids of the
                                                  two models are NOT the same clusters)
    results/clustering/*.csv, *.png          (experiments E08 / E09, metrics, profiles, plots)
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CLUSTERING_MODELS,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
)
from src.data import get_features, get_train_test
from src.features import ENGINEERED_NUMERIC_FEATURES, FeatureEngineer
from src.preprocessing import build_preprocessor

warnings.filterwarnings("ignore", category=FutureWarning)

RESULTS_CLUSTERING = RESULTS_DIR / "clustering"
CLUSTER_NAMES_PATH = MODELS_DIR / "clustering" / "cluster_names.json"                  # K-Means++ ids
CLUSTER_NAMES_RANDOM_PATH = MODELS_DIR / "clustering" / "cluster_names_random.json"   # K-Means Random ids

K_RANGE = list(range(2, 11))
SILHOUETTE_SAMPLE = 10_000          # silhouette on the full train set is too slow
HIERARCHICAL_SAMPLE = 4_000         # same sample for K-Means++ vs Hierarchical (E09)
INIT_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # E08: 10 random seeds
MIN_K_FOR_SELECTION = 3             # see select_k(): k=2 only isolates long-stay listings

# ---- Clustering feature set --------------------------------------------------
# Same building blocks as src/preprocessing.py (FeatureEngineer, imputers, scaler,
# OneHotEncoder) but on a smaller column set:
#   * "neighbourhood" (220 one-hot columns) is dropped: it would drown every other
#     feature in K-Means (distance-based). Location is kept through
#     neighbourhood_group + distance_to_center_km.
#   * raw latitude / longitude are dropped for the same reason (distance_to_center_km
#     already carries the location signal and avoids double counting).
#   * price / price_category are NOT inputs (they are never in config.FEATURES).
REVIEWS_FEATURE = "reviews_per_month"
CLUSTER_NUMERIC = [
    "minimum_nights",
    "number_of_reviews",
    "calculated_host_listings_count",
    "availability_365",
] + ENGINEERED_NUMERIC_FEATURES
CLUSTER_CATEGORICAL = ["neighbourhood_group", "room_type"]


def build_clustering_preprocessor() -> Pipeline:
    reviews_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("scaler", StandardScaler()),
        ]
    )
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [
            ("reviews", reviews_pipeline, [REVIEWS_FEATURE]),
            ("num", numeric_pipeline, CLUSTER_NUMERIC),
            ("cat", categorical_pipeline, CLUSTER_CATEGORICAL),
        ]
    )
    return Pipeline([("engineer", FeatureEngineer()), ("columns", columns)])


# ---- Metrics -------------------------------------------------------------------
def cluster_metrics(Z, labels, sample_size=SILHOUETTE_SAMPLE):
    n_clusters = len(np.unique(labels))
    if n_clusters < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    sil_kwargs = {"sample_size": sample_size, "random_state": RANDOM_STATE} if len(Z) > sample_size else {}
    return {
        "silhouette": silhouette_score(Z, labels, **sil_kwargs),
        "davies_bouldin": davies_bouldin_score(Z, labels),
        "calinski_harabasz": calinski_harabasz_score(Z, labels),
    }


def fit_kmeans(Z, k, init, seed=RANDOM_STATE, n_init=10):
    start = time.perf_counter()
    model = KMeans(n_clusters=k, init=init, n_init=n_init, random_state=seed).fit(Z)
    return model, time.perf_counter() - start


# ---- Optimal K -----------------------------------------------------------------
def k_sweep(Z, k_range=K_RANGE):
    rows = []
    for k in k_range:
        model, seconds = fit_kmeans(Z, k, "k-means++")
        row = {"k": k, "inertia": model.inertia_, "n_iter": model.n_iter_, "train_time_s": seconds}
        row.update(cluster_metrics(Z, model.labels_))
        row["smallest_cluster_pct"] = 100 * np.bincount(model.labels_).min() / len(Z)
        rows.append(row)
    return pd.DataFrame(rows)


def select_k(sweep: pd.DataFrame) -> int:
    """Highest silhouette among k >= MIN_K_FOR_SELECTION.

    k = 2 is excluded on purpose: its silhouette is high only because K-Means splits off
    the small long-stay group (minimum_nights >= 30) from everybody else, which is not
    a useful market segmentation. This is verified in the notebook (profiles of k=2).
    """
    candidates = sweep[sweep["k"] >= MIN_K_FOR_SELECTION]
    return int(candidates.loc[candidates["silhouette"].idxmax(), "k"])


# ---- E08: Random init vs K-Means++ ---------------------------------------------
def experiment_e08(Z, k, seeds=INIT_SEEDS):
    rows = []
    for init_name, init in [("Random", "random"), ("K-Means++", "k-means++")]:
        for seed in seeds:
            # n_init=1 so that only the initialisation differs between the two methods
            model, seconds = fit_kmeans(Z, k, init, seed=seed, n_init=1)
            row = {
                "init": init_name,
                "seed": seed,
                "inertia": model.inertia_,
                "n_iter": model.n_iter_,
                "train_time_s": seconds,
            }
            row.update(cluster_metrics(Z, model.labels_))
            rows.append(row)
    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby("init")
        .agg(["mean", "std", "min", "max"])
        .drop(columns="seed")
    )
    summary.columns = ["_".join(col) for col in summary.columns]
    return runs, summary.reset_index()


# ---- E09: K-Means++ vs Hierarchical --------------------------------------------
def experiment_e09(Z, k, sample_size=HIERARCHICAL_SAMPLE):
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(Z), size=min(sample_size, len(Z)), replace=False)
    Zs = Z[sample_idx]
    rows, labels_by_method = [], {}

    model, seconds = fit_kmeans(Zs, k, "k-means++")
    labels_by_method["K-Means++"] = model.labels_
    row = {"method": "K-Means++", "linkage": "-", "train_time_s": seconds, "n_iter": model.n_iter_}
    row.update(cluster_metrics(Zs, model.labels_, sample_size=len(Zs)))
    row["smallest_cluster_pct"] = 100 * np.bincount(model.labels_).min() / len(Zs)
    rows.append(row)

    for link in ["ward", "complete", "average"]:
        start = time.perf_counter()
        labels = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(Zs)
        seconds = time.perf_counter() - start
        labels_by_method[f"Hierarchical-{link}"] = labels
        row = {"method": "Hierarchical", "linkage": link, "train_time_s": seconds, "n_iter": np.nan}
        row.update(cluster_metrics(Zs, labels, sample_size=len(Zs)))
        row["smallest_cluster_pct"] = 100 * np.bincount(labels).min() / len(Zs)
        rows.append(row)
    return pd.DataFrame(rows), sample_idx, labels_by_method


# ---- Feature set comparison (supports the choice of clustering features) -------
def compare_feature_sets(X_train, k_list=(3, 4, 5, 6, 7, 8)):
    rows = []
    for name, pre in [
        ("Shared full pipeline (239 cols, with neighbourhood one-hot)", build_preprocessor()),
        ("Clustering pipeline (17 cols, no neighbourhood / raw lat-lon)", build_clustering_preprocessor()),
    ]:
        Z = pre.fit_transform(X_train)
        for k in k_list:
            model, _ = fit_kmeans(Z, k, "k-means++")
            row = {"feature_set": name, "n_columns": Z.shape[1], "k": k}
            row.update(cluster_metrics(Z, model.labels_))
            rows.append(row)
    return pd.DataFrame(rows)


# ---- Profiles and names --------------------------------------------------------
def build_profiles(train_df: pd.DataFrame, labels) -> pd.DataFrame:
    df = train_df.copy()
    df["cluster"] = labels
    df = add_profile_columns(df)
    grouped = df.groupby("cluster")
    profile = pd.DataFrame(
        {
            "size": grouped.size(),
            "size_pct": 100 * grouped.size() / len(df),
            "top_borough": grouped["neighbourhood_group"].agg(lambda s: s.mode().iloc[0]),
            "top_borough_pct": grouped["neighbourhood_group"].agg(lambda s: 100 * s.value_counts(normalize=True).iloc[0]),
            "top_room_type": grouped["room_type"].agg(lambda s: s.mode().iloc[0]),
            "top_room_type_pct": grouped["room_type"].agg(lambda s: 100 * s.value_counts(normalize=True).iloc[0]),
            "avg_distance_to_center_km": grouped["distance_to_center_km"].mean(),
            "avg_availability_365": grouped["availability_365"].mean(),
            "median_minimum_nights": grouped["minimum_nights"].median(),
            "pct_long_stay": 100 * grouped["is_long_stay"].mean(),
            "avg_number_of_reviews": grouped["number_of_reviews"].mean(),
            "pct_without_reviews": 100 * (1 - grouped["has_reviews"].mean()),
            "avg_host_listings": grouped["calculated_host_listings_count"].mean(),
            "pct_multi_listing_host": 100 * grouped["is_multi_listing_host"].mean(),
            # descriptive only: price is NOT used to fit the clusters
            "median_price_post_hoc": grouped["price"].median(),
        }
    )
    return profile.round(2)


def add_profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    return FeatureEngineer().transform(df)


def name_clusters(profile: pd.DataFrame) -> dict:
    """Rule-based names built from the real profile (no hand-typed ids).

    Names stay correct even if the cluster ids come out in a different order on
    another machine / scikit-learn version.
    """
    names, used = {}, {}
    for cluster_id, row in profile.iterrows():
        room = {"Entire home/apt": "Entire Homes", "Private room": "Private Rooms", "Shared room": "Shared Rooms"}[row["top_room_type"]]
        borough = row["top_borough"]
        tags = []
        if row["pct_long_stay"] >= 50:
            tags.append("Long-Stay")
        if row["avg_host_listings"] >= 5 or row["pct_multi_listing_host"] >= 60:
            tags.append("Multi-Listing Hosts")
        if row["pct_without_reviews"] >= 60:
            tags.append("No Reviews")
        elif row["avg_number_of_reviews"] >= 40:
            tags.append("Well-Reviewed")
        if row["avg_availability_365"] >= 200:
            tags.append("High Availability")
        elif row["avg_availability_365"] <= 40:
            tags.append("Low Availability")
        name = f"{room} - {borough}" + (f" ({', '.join(tags)})" if tags else "")
        used[name] = used.get(name, 0) + 1
        if used[name] > 1:
            name = f"{name} #{used[name]}"
        names[int(cluster_id)] = name
    return names


# ---- Plots ---------------------------------------------------------------------
def save_plots(sweep, runs_e08, e09, Z, labels, sample_idx, profile, names, k):
    out = RESULTS_CLUSTERING
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweep["k"], sweep["inertia"], marker="o")
    ax.axvline(k, color="tab:red", ls="--", label=f"chosen k = {k}")
    ax.set(xlabel="Number of clusters (k)", ylabel="Inertia (WCSS)", title="Elbow curve - K-Means++")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "elbow_curve.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweep["k"], sweep["silhouette"], marker="o", color="tab:green")
    ax.axvline(k, color="tab:red", ls="--", label=f"chosen k = {k}")
    ax.set(xlabel="Number of clusters (k)", ylabel="Silhouette score", title="Silhouette analysis - K-Means++")
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "silhouette_analysis.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric in zip(axes, ["silhouette", "davies_bouldin", "calinski_harabasz"]):
        data = [runs_e08.loc[runs_e08["init"] == init, metric] for init in ["Random", "K-Means++"]]
        ax.boxplot(data, tick_labels=["Random", "K-Means++"])
        ax.set_title(metric)
    fig.suptitle(f"E08: Random init vs K-Means++ ({runs_e08['seed'].nunique()} seeds, k={k})")
    fig.tight_layout(); fig.savefig(out / "e08_random_vs_kmeanspp.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    labels_e09 = [f"{r.method}\n{r.linkage}" if r.linkage != "-" else r.method for r in e09.itertuples()]
    for ax, metric in zip(axes, ["silhouette", "davies_bouldin", "calinski_harabasz"]):
        ax.bar(labels_e09, e09[metric], color=["tab:blue", "tab:orange", "tab:orange", "tab:orange"])
        ax.set_title(metric); ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(f"E09: K-Means++ vs Hierarchical (same {HIERARCHICAL_SAMPLE} listings, k={k})")
    fig.tight_layout(); fig.savefig(out / "e09_kmeanspp_vs_hierarchical.png"); plt.close(fig)

    # PCA visualisation of the final clusters
    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(Z), size=min(8000, len(Z)), replace=False)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
    P = pca.transform(Z[idx])
    fig, ax = plt.subplots(figsize=(8, 6))
    for cid in sorted(names):
        mask = labels[idx] == cid
        ax.scatter(P[mask, 0], P[mask, 1], s=6, alpha=0.6, label=f"{cid}: {names[cid]}")
    ax.set(
        xlabel=f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}% var)",
        ylabel=f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}% var)",
        title=f"PCA view of the {k} K-Means++ clusters (8,000-listing sample)",
    )
    ax.legend(fontsize=7, markerscale=2, loc="best")
    fig.tight_layout(); fig.savefig(out / "pca_clusters.png"); plt.close(fig)

    # dendrogram (Ward) on the E09 sample
    Zs = Z[sample_idx]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    dendrogram(linkage(Zs, method="ward"), truncate_mode="lastp", p=30, ax=ax, no_labels=True)
    ax.set(title=f"Dendrogram - Ward linkage (truncated to 30 leaves, {len(Zs)} listings)", ylabel="Distance")
    fig.tight_layout(); fig.savefig(out / "dendrogram_ward.png"); plt.close(fig)

    # profile heatmap + sizes
    cols = [
        "avg_distance_to_center_km", "avg_availability_365", "median_minimum_nights",
        "avg_number_of_reviews", "avg_host_listings", "pct_long_stay",
        "pct_without_reviews", "pct_multi_listing_host",
    ]
    norm = (profile[cols] - profile[cols].min()) / (profile[cols].max() - profile[cols].min()).replace(0, 1)
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(profile) + 2))
    im = ax.imshow(norm.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(profile))); ax.set_yticklabels([f"{i}: {names[i]}" for i in profile.index], fontsize=8)
    for i in range(norm.shape[0]):
        for j, col in enumerate(cols):
            ax.text(j, i, f"{profile[col].iloc[i]:g}", ha="center", va="center", fontsize=7)
    ax.set_title("Cluster profiles (colour = scaled per column, numbers = real values)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout(); fig.savefig(out / "cluster_profiles_heatmap.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(profile) + 1.5))
    ax.barh([f"{i}: {names[i]}" for i in profile.index], profile["size_pct"])
    ax.set(xlabel="% of training listings", title="Cluster sizes")
    ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(out / "cluster_sizes.png"); plt.close(fig)


# ---- Main ----------------------------------------------------------------------
def main():
    RESULTS_CLUSTERING.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "clustering").mkdir(parents=True, exist_ok=True)

    train_df, test_df = get_train_test()
    X_train, X_test = get_features(train_df), get_features(test_df)
    print(f"train {X_train.shape}, test {X_test.shape}")

    preprocessor = build_clustering_preprocessor().fit(X_train)
    Z_train, Z_test = preprocessor.transform(X_train), preprocessor.transform(X_test)
    print(f"clustering matrix: {Z_train.shape[1]} columns")

    compare_feature_sets(X_train).round(4).to_csv(RESULTS_CLUSTERING / "feature_set_comparison.csv", index=False)

    sweep = k_sweep(Z_train)
    sweep.round(4).to_csv(RESULTS_CLUSTERING / "k_selection.csv", index=False)
    k = select_k(sweep)
    print(f"chosen k = {k}")

    runs, summary = experiment_e08(Z_train, k)
    runs.round(4).to_csv(RESULTS_CLUSTERING / "E08_runs.csv", index=False)
    summary.round(4).to_csv(RESULTS_CLUSTERING / "E08_random_vs_kmeanspp.csv", index=False)

    e09, sample_idx, _ = experiment_e09(Z_train, k)
    e09.round(4).to_csv(RESULTS_CLUSTERING / "E09_kmeanspp_vs_hierarchical.csv", index=False)

    # ---- final models (Pipeline = clustering preprocessing + K-Means) ----------
    metrics_rows, fitted = [], {}
    for display_name, init in [("K-Means Random", "random"), ("K-Means++", "k-means++")]:
        model, seconds = fit_kmeans(Z_train, k, init)
        # the preprocessor is already fitted on the training data; the model was fitted on its output
        pipeline = Pipeline([("preprocessing", preprocessor), ("model", model)])
        path = Path(CLUSTERING_MODELS[display_name])
        joblib.dump(pipeline, path)
        row = {"model": display_name, "k": k, "train_time_s": round(seconds, 3),
               "n_iter": model.n_iter_, "inertia": model.inertia_,
               "model_size_kb": round(path.stat().st_size / 1024, 1)}
        row.update(cluster_metrics(Z_train, model.labels_))
        test_labels = model.predict(Z_test)
        row.update({f"test_{key}": value for key, value in cluster_metrics(Z_test, test_labels).items()})
        metrics_rows.append(row)
        fitted[display_name] = (model, pipeline)

    plus_model, _ = fitted["K-Means++"]
    labels = plus_model.labels_

    for _, hrow in e09[e09["method"] == "Hierarchical"].iterrows():
        metrics_rows.append({
            "model": f"Hierarchical ({hrow['linkage']}, {HIERARCHICAL_SAMPLE}-listing sample)",
            "k": k, "train_time_s": round(hrow["train_time_s"], 3),
            "silhouette": hrow["silhouette"], "davies_bouldin": hrow["davies_bouldin"],
            "calinski_harabasz": hrow["calinski_harabasz"],
        })
    pd.DataFrame(metrics_rows).round(4).to_csv(RESULTS_CLUSTERING / "metrics.csv", index=False)

    profile = build_profiles(train_df, labels)
    names = name_clusters(profile)
    profile.insert(0, "name", [names[i] for i in profile.index])
    profile.to_csv(RESULTS_CLUSTERING / "cluster_profiles.csv", index_label="cluster")
    CLUSTER_NAMES_PATH.write_text(json.dumps({str(k_): v for k_, v in names.items()}, indent=2), encoding="utf-8")

    stability = pd.DataFrame({
        "train_pct": 100 * np.bincount(labels, minlength=k) / len(labels),
        "test_pct": 100 * np.bincount(plus_model.predict(Z_test), minlength=k) / len(Z_test),
    }).round(2)
    stability.insert(0, "name", [names[i] for i in stability.index])
    stability.to_csv(RESULTS_CLUSTERING / "cluster_stability_train_vs_test.csv", index_label="cluster")

    # K-Means Random converges to a different partition, so its cluster ids do not match the
    # K-Means++ ids. Give it its own profiles and names so the app never mixes the two.
    random_model, _ = fitted["K-Means Random"]
    random_profile = build_profiles(train_df, random_model.labels_)
    random_names = name_clusters(random_profile)
    random_profile.insert(0, "name", [random_names[i] for i in random_profile.index])
    random_profile.to_csv(RESULTS_CLUSTERING / "cluster_profiles_random.csv", index_label="cluster")
    CLUSTER_NAMES_RANDOM_PATH.write_text(
        json.dumps({str(k_): v for k_, v in random_names.items()}, indent=2), encoding="utf-8"
    )

    save_plots(sweep, runs, e09, Z_train, labels, sample_idx, profile.drop(columns="name"), names, k)

    print(pd.DataFrame(metrics_rows).round(4).to_string(index=False))
    print(profile.to_string())


if __name__ == "__main__":
    main()
