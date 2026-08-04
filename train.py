from pathlib import Path
import joblib

from src.data.ingest import load_data
from src.data.preprocessing import clean_data, handle_missing
from src.features.engineering import filter_features,create_features, drop_features
from src.features.scaling import fit_scaler
from src.models.pca import fit_pca
from src.models.kmean import fit_kmeans
from src.models.gmm import fit_gmm
from src.utils.metrics import clustering_metrics
from src.utils.io import save_model


DATA_PATH = "data/raw/players_data-2024_2025.csv"
MODEL_DIR = Path("models")

N_CLUSTERS = 5
N_COMPONENTS = 5


def evaluate_model(name, X, labels):
    print(f"\n{name} Metrics")
    print("-" * 30)

    scores = clustering_metrics(X, labels)

    for metric, value in scores.items():
        print(f"{metric}: {value:.4f}")

    return scores


def main():

    MODEL_DIR.mkdir(exist_ok=True)

    # ---------------------
    # Load Data
    # ---------------------
    print("Loading data...")
    df = load_data(DATA_PATH)


    # ---------------------
    # Preprocessing
    # ---------------------
    print("Cleaning data...")
    df = clean_data(df)


    # ---------------------
    # Feature Engineering
    # ---------------------
    print("Filtering features...")
    df = filter_features(df)

    print("Creating features...")
    df = create_features(df)

    df = drop_features(df)

    df = handle_missing(df)

    print(df.columns)
    # Save feature order
    joblib.dump(
        df.columns.tolist(),
        MODEL_DIR / "features.joblib"
    )


    # ---------------------
    # Scaling
    # ---------------------
    print("Scaling features...")
    X_scaled, scaler = fit_scaler(df)


    # ---------------------
    # PCA
    # ---------------------
    print("Applying PCA...")
    X_pca, pca = fit_pca(
        X_scaled,
        n_components=N_COMPONENTS
    )


    # ---------------------
    # KMeans
    # ---------------------
    print("\nTraining KMeans...")
    
    kmeans_model, kmeans_labels = fit_kmeans(
        X_pca,
        N_CLUSTERS
    )

    kmeans_scores = evaluate_model(
        "KMeans",
        X_pca,
        kmeans_labels
    )


    # ---------------------
    # GMM
    # ---------------------
    print("\nTraining GMM...")

    gmm_model, gmm_labels = fit_gmm(
        X_pca,
        N_CLUSTERS
    )

    gmm_scores = evaluate_model(
        "GMM",
        X_pca,
        gmm_labels
    )


    # ---------------------
    # Save Everything
    # ---------------------
    print("\nSaving models...")

    save_model(
        scaler,
        MODEL_DIR / "scaler.joblib"
    )

    save_model(
        pca,
        MODEL_DIR / "pca.joblib"
    )

    save_model(
        kmeans_model,
        MODEL_DIR / "kmeans.joblib"
    )

    save_model(
        gmm_model,
        MODEL_DIR / "gmm.joblib"
    )


    # Save metrics
    joblib.dump(
        {
            "kmeans": kmeans_scores,
            "gmm": gmm_scores
        },
        MODEL_DIR / "metrics.joblib"
    )


    print("\nTraining complete!")


if __name__ == "__main__":
    main()