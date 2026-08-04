from sklearn.decomposition import PCA
import pandas as pd

def fit_pca(df, n_components=6):
    pca = PCA(n_components=n_components, random_state=42)

    X_pca = pca.fit_transform(df)

    columns = [f"PC{i+1}" for i in range(X_pca.shape[1])]

    return (
        pd.DataFrame(X_pca, columns=columns, index=df.index),
        pca,
    )


def transform_pca(df, pca):
    X_pca = pca.transform(df)

    columns = [f"PC{i+1}" for i in range(X_pca.shape[1])]

    return pd.DataFrame(X_pca, columns=columns, index=df.index)