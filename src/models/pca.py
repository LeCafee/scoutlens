"""Principal Component Analysis helpers."""

import pandas as pd
from sklearn.decomposition import PCA


def fit_pca(df, n_components: int = 6, random_state: int = 42):
    pca = PCA(n_components=n_components, random_state=random_state)
    values = pca.fit_transform(df)
    columns = [f"PC{i + 1}" for i in range(values.shape[1])]
    return pd.DataFrame(values, columns=columns, index=df.index), pca


def transform_pca(df, pca):
    values = pca.transform(df)
    columns = [f"PC{i + 1}" for i in range(values.shape[1])]
    return pd.DataFrame(values, columns=columns, index=df.index)
