"""
Unsupervised Learning Model
============================
Reads CSV datasets from the 'datasets/' folder.
Applies clustering (KMeans, DBSCAN) and dimensionality reduction (PCA).
Does not require a 'target' column.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

from utils import print_header, print_section, print_metric

DATASETS_DIR = os.path.join(os.path.dirname(__file__), "datasets")


def load_datasets():
    files = [f for f in os.listdir(DATASETS_DIR) if f.endswith(".csv")]
    if not files:
        print("  No CSV files found in datasets/")
        return []
    datasets = []
    for f in sorted(files):
        path = os.path.join(DATASETS_DIR, f)
        df = pd.read_csv(path)
        datasets.append((f, df))
        print(f"  Loaded: {f} ({df.shape[0]} rows, {df.shape[1]} columns)")
    return datasets


def prepare_features(df: pd.DataFrame) -> tuple:
    """Prepare numeric features, dropping the target column if present."""
    X = df.copy()
    if "target" in X.columns:
        X = X.drop(columns=["target"])

    # Encode categoricals
    for col in X.columns:
        if pd.api.types.is_string_dtype(X[col]) or X[col].dtype.name == "category":
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    X = X.fillna(X.median(numeric_only=True))
    feature_names = list(X.columns)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, feature_names


def find_optimal_k(X, max_k=10):
    """Find optimal k using silhouette score."""
    max_k = min(max_k, len(X) - 1)
    sil_scores = []
    k_range = range(2, max_k + 1)

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil_scores.append(silhouette_score(X, labels))

    best_k = list(k_range)[np.argmax(sil_scores)]
    return best_k, list(k_range), sil_scores


def run_kmeans(X, feature_names, n_clusters):
    print_section(f"KMeans Clustering (k={n_clusters})")

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X)

    print_metric("Silhouette Score", silhouette_score(X, labels))
    print_metric("Calinski-Harabasz Index", calinski_harabasz_score(X, labels))
    print_metric("Davies-Bouldin Index", davies_bouldin_score(X, labels))

    print_section("Cluster Distribution")
    unique, counts = np.unique(labels, return_counts=True)
    for cluster, count in zip(unique, counts):
        pct = count / len(labels) * 100
        bar = "#" * int(pct / 2)
        print(f"    Cluster {cluster}: {count:>5} samples ({pct:5.1f}%) {bar}")

    print_section("Centroids (scaled values)")
    for i, centroid in enumerate(model.cluster_centers_):
        top_features = np.argsort(np.abs(centroid))[::-1][:5]
        features_str = ", ".join(
            f"{feature_names[j]}={centroid[j]:.2f}" for j in top_features
        )
        print(f"    Cluster {i}: {features_str}")

    return labels


def run_dbscan(X):
    print_section("DBSCAN Clustering")

    model = DBSCAN(eps=0.8, min_samples=5)
    labels = model.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    print_metric("Clusters found", n_clusters)
    print_metric("Noise points", n_noise)
    print_metric("Noise percentage", f"{n_noise / len(labels) * 100:.1f}%")

    if n_clusters >= 2:
        mask = labels != -1
        if mask.sum() > n_clusters:
            print_metric("Silhouette Score (no noise)", silhouette_score(X[mask], labels[mask]))

    if n_clusters > 0:
        print_section("DBSCAN Cluster Distribution")
        unique, counts = np.unique(labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            name = "Noise" if cluster == -1 else f"Cluster {cluster}"
            pct = count / len(labels) * 100
            bar = "#" * int(pct / 2)
            print(f"    {name}: {count:>5} samples ({pct:5.1f}%) {bar}")

    return labels


def run_pca(X, feature_names):
    print_section("Principal Component Analysis (PCA)")

    n_components = min(len(feature_names), 5, X.shape[0])
    pca = PCA(n_components=n_components)
    pca.fit_transform(X)

    print_metric("Components", n_components)
    cumulative = 0.0
    for i, var in enumerate(pca.explained_variance_ratio_):
        cumulative += var
        bar = "#" * int(var * 50)
        print(f"    PC{i + 1}: {var * 100:5.1f}% (cumul: {cumulative * 100:5.1f}%) {bar}")

    print_section("Feature Contribution to PC1")
    loadings = np.abs(pca.components_[0])
    top_idx = np.argsort(loadings)[::-1][:5]
    for idx in top_idx:
        bar = "#" * int(loadings[idx] * 30)
        print(f"    {feature_names[idx]}: {loadings[idx]:.4f} {bar}")


def analyze_dataset(name: str, df: pd.DataFrame):
    print_header(f"Dataset: {name}", "UNSUPERVISED")

    X_scaled, feature_names = prepare_features(df)

    print_section("Dataset Info")
    print_metric("Rows", X_scaled.shape[0])
    print_metric("Features used", X_scaled.shape[1])
    print_metric("Features", ", ".join(feature_names))

    # PCA
    run_pca(X_scaled, feature_names)

    # KMeans with optimal k
    best_k, k_range, sil_scores = find_optimal_k(X_scaled)
    print_section("Optimal K Search (Silhouette)")
    for k, score in zip(k_range, sil_scores):
        marker = " <-- best" if k == best_k else ""
        print(f"    k={k}: {score:.4f}{marker}")

    run_kmeans(X_scaled, feature_names, best_k)

    # DBSCAN
    run_dbscan(X_scaled)


def main():
    print("\n" + "=" * 60)
    print("  UNSUPERVISED LEARNING - Dataset Analysis")
    print("=" * 60)

    datasets = load_datasets()
    if not datasets:
        print("\n  No datasets found. Run generate_datasets.py first.")
        print("  Or place CSV files in the 'datasets/' folder.\n")
        return

    for name, df in datasets:
        analyze_dataset(name, df)

    print(f"\n{'=' * 60}")
    print(f"  Unsupervised analysis complete ({len(datasets)} datasets)")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
