"""Gaussian Mixture Model helpers."""

from sklearn.mixture import GaussianMixture


def fit_gmm(X, n_components: int, random_state: int = 42):
    model = GaussianMixture(
        n_components=n_components,
        random_state=random_state,
        covariance_type="full",
    )
    labels = model.fit_predict(X)
    return model, labels


def predict_clusters(model, X):
    return model.predict(X)
