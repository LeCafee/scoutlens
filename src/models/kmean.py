"""KMeans helpers."""

from sklearn.cluster import KMeans


def fit_kmeans(X, n_clusters: int, random_state: int = 42):
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init="auto",
    )
    labels = model.fit_predict(X)
    return model, labels


def predict_clusters(model, X):
    return model.predict(X)
