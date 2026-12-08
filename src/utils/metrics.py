"""Clustering evaluation metrics."""

from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def clustering_metrics(X, labels):
    """Return internal clustering metrics for a non-degenerate partition."""
    unique_labels = set(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        raise ValueError("Clustering metrics require between 2 and n_samples - 1 clusters.")

    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }
