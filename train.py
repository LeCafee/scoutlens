"""Train the complete ScoutLens preprocessing and clustering pipeline.

Run from any working directory:
    python train.py

Optional configuration:
    python train.py --n-components 6 --n-clusters 5 --min-appearances 20
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from src.data.ingest import load_data
from src.data.preprocessing import clean_data, handle_missing
from src.features.engineering import create_features, drop_features, filter_features
from src.features.scaling import fit_scaler
from src.models.alignment import align_gmm_to_kmeans
from src.models.gmm import fit_gmm
from src.models.kmean import fit_kmeans
from src.models.pca import fit_pca
from src.utils.cluster_labels import CLUSTER_LABELS
from src.utils.io import save_model
from src.utils.metrics import clustering_metrics


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "raw" / "players_data-2024_2025.csv"
MODEL_DIR = ROOT_DIR / "models"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "reports"

METADATA_COLUMNS = [
    "Player", "Nation", "Pos", "Squad", "Comp", "Age", "MP", "Starts", "Min", "90s"
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ScoutLens player playstyle models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the raw player CSV.")
    parser.add_argument("--min-appearances", type=int, default=20, help="Minimum appearances required.")
    parser.add_argument("--n-components", type=int, default=6, help="Number of PCA components.")
    parser.add_argument("--n-clusters", type=int, default=5, help="Number of playstyle clusters.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def make_player_ids(metadata: pd.DataFrame) -> pd.Series:
    """Create stable row identifiers that distinguish same-name players."""
    base = (
        metadata["Player"].astype(str).str.strip()
        + "|" + metadata["Squad"].astype(str).str.strip()
        + "|" + metadata["Comp"].astype(str).str.strip()
    )
    occurrence = base.groupby(base).cumcount()
    return base.where(occurrence.eq(0), base + "|" + occurrence.astype(str))


def build_cluster_exports(
    metadata: pd.DataFrame,
    features: pd.DataFrame,
    pca_values: pd.DataFrame,
    scaled_values: pd.DataFrame,
    kmeans_labels: np.ndarray,
    gmm_labels: np.ndarray,
    gmm_probabilities: np.ndarray,
    kmeans_model,
) -> dict[str, pd.DataFrame]:
    """Build consistent player, PCA, profile, and representative-player exports."""
    metadata = metadata.reset_index(drop=True).copy()
    features = features.reset_index(drop=True).copy()
    pca_values = pca_values.reset_index(drop=True).copy()
    scaled_values = scaled_values.reset_index(drop=True).copy()

    metadata.insert(0, "Player_ID", make_player_ids(metadata))
    metadata["Player_Label"] = (
        metadata["Player"].astype(str)
        + " — " + metadata["Squad"].astype(str)
        + " · " + metadata["Comp"].astype(str)
        + " (" + metadata["Pos"].astype(str) + ")"
    )

    player_results = metadata.copy()
    player_results = pd.concat([player_results, features], axis=1)
    player_results["KMeans"] = kmeans_labels
    player_results["KMeans_Playstyle"] = [CLUSTER_LABELS[int(label)] for label in kmeans_labels]
    player_results["GMM"] = gmm_labels
    player_results["GMM_Playstyle"] = [CLUSTER_LABELS[int(label)] for label in gmm_labels]

    for cluster_id, label in CLUSTER_LABELS.items():
        player_results[f"GMM - {label} (%)"] = np.round(
            gmm_probabilities[:, cluster_id] * 100, 2
        )

    pca_export = metadata[["Player_ID", "Player", "Squad", "Comp", "Pos"]].copy()
    pca_export = pd.concat([pca_export, pca_values], axis=1)
    pca_export["KMeans"] = kmeans_labels
    pca_export["KMeans_Playstyle"] = player_results["KMeans_Playstyle"]
    pca_export["GMM"] = gmm_labels
    pca_export["GMM_Playstyle"] = player_results["GMM_Playstyle"]

    # Cluster profiles are reported as mean z-scores, so features measured on
    # different scales can be compared on the same chart.
    cluster_profiles = scaled_values.copy()
    cluster_profiles["KMeans"] = kmeans_labels
    cluster_profiles = cluster_profiles.groupby("KMeans").mean().reindex(
        sorted(CLUSTER_LABELS)
    )
    cluster_profiles.insert(
        0,
        "Playstyle",
        [CLUSTER_LABELS[int(cluster)] for cluster in cluster_profiles.index],
    )
    cluster_profiles.index.name = "KMeans"
    cluster_profiles = cluster_profiles.reset_index()

    representatives = []
    pca_array = pca_values.to_numpy(dtype=float)
    for cluster_id, label in CLUSTER_LABELS.items():
        member_indices = np.flatnonzero(kmeans_labels == cluster_id)
        centroid = kmeans_model.cluster_centers_[cluster_id]
        distances = np.linalg.norm(pca_array[member_indices] - centroid, axis=1)
        nearest_order = np.argsort(distances)[:10]
        for rank, local_index in enumerate(nearest_order, start=1):
            row_index = int(member_indices[local_index])
            record = metadata.iloc[row_index][
                ["Player_ID", "Player", "Squad", "Comp", "Pos", "Age", "MP", "Min"]
            ].to_dict()
            record.update({
                "KMeans": cluster_id,
                "Playstyle": label,
                "Centroid_Distance": float(distances[local_index]),
                "Representative_Rank": rank,
            })
            representatives.append(record)
    representative_players = pd.DataFrame(representatives)

    processed_with_name = metadata[["Player", "Pos"]].copy()
    processed_with_name = pd.concat([processed_with_name, scaled_values], axis=1)

    return {
        "players": player_results,
        "pca": pca_export,
        "profiles": cluster_profiles,
        "representatives": representative_players,
        "processed": scaled_values,
        "processed_with_name": processed_with_name,
    }


def save_pca_experiment_exports(
    scaled_features: pd.DataFrame,
    random_state: int,
    n_clusters: int,
) -> pd.DataFrame:
    """Refresh notebook PCA exports and compare five-cluster alternatives.

    The GMM model-selection experiments use ``n_init=10`` to match the
    exploratory notebook configuration. The final production GMM is fitted
    separately with the original default single initialization.
    """
    experiment_rows = []
    for threshold in [2, 6, 0.85, 0.90, 0.95]:
        experiment = PCA(n_components=threshold, random_state=random_state)
        coordinates = experiment.fit_transform(scaled_features)
        columns = [f"PC{index + 1}" for index in range(coordinates.shape[1])]
        output = pd.DataFrame(coordinates, columns=columns)
        suffix = str(threshold)
        output.to_csv(PROCESSED_DIR / f"df_pca_{suffix}.csv", index=False)

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init="auto",
        )
        kmeans_labels = kmeans.fit_predict(coordinates)

        gmm = GaussianMixture(
            n_components=n_clusters,
            random_state=random_state,
            covariance_type="full",
            n_init=10,
        )
        gmm_labels = gmm.fit_predict(coordinates)

        if isinstance(threshold, float):
            setting_label = f"{threshold:.0%} variance"
        else:
            setting_label = f"{threshold} components"

        experiment_rows.append({
            "PCA setting": setting_label,
            "Components": int(coordinates.shape[1]),
            "Variance explained": float(experiment.explained_variance_ratio_.sum()),
            "KMeans silhouette": float(silhouette_score(coordinates, kmeans_labels)),
            "GMM silhouette (10 initializations)": float(silhouette_score(coordinates, gmm_labels)),
            "GMM AIC": float(gmm.aic(coordinates)),
            "GMM BIC": float(gmm.bic(coordinates)),
        })

    selection = pd.DataFrame(experiment_rows)
    selection.to_csv(REPORT_DIR / "model_selection.csv", index=False)
    return selection


def run_training(args: argparse.Namespace) -> dict:
    """Execute training, evaluation, and all exports as one consistent run."""
    data_path = args.data if args.data.is_absolute() else (Path.cwd() / args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {data_path}")
    if args.min_appearances < 0:
        raise ValueError("--min-appearances must be zero or greater.")
    if args.n_clusters < 2:
        raise ValueError("--n-clusters must be at least 2.")
    if args.n_components < 2:
        raise ValueError("--n-components must be at least 2.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("SCOUTLENS | PLAYER PLAYSTYLE CLUSTERING")
    print("=" * 64)

    print("\n[1/8] Loading raw player statistics...")
    raw_df = load_data(data_path)
    print(f"      Loaded {len(raw_df):,} player records and {len(raw_df.columns):,} columns.")

    print("\n[2/8] Filtering and cleaning player records...")
    cleaned_df = clean_data(raw_df, min_appearances=args.min_appearances).reset_index(drop=True)
    if len(cleaned_df) <= args.n_clusters:
        raise ValueError("Not enough player records remain after filtering to train the requested clusters.")
    missing_metadata = sorted(set(METADATA_COLUMNS).difference(cleaned_df.columns))
    if missing_metadata:
        raise ValueError(f"Raw dataset is missing metadata columns: {missing_metadata}")
    metadata = cleaned_df[METADATA_COLUMNS].copy()
    print(f"      Retained {len(cleaned_df):,} outfield player records.")

    print("\n[3/8] Engineering the 42 model features...")
    X = filter_features(cleaned_df)
    X = create_features(X)
    X = drop_features(X)
    X = handle_missing(X).astype(float)
    features = X.columns.tolist()
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Feature matrix contains non-finite values after cleaning.")
    if args.n_components > min(X.shape):
        raise ValueError(
            f"PCA components ({args.n_components}) cannot exceed min(samples, features) ({min(X.shape)})."
        )
    print(f"      Feature matrix: {X.shape[0]:,} players × {X.shape[1]} features.")

    print("\n[4/8] Scaling features and fitting PCA...")
    X_scaled, scaler = fit_scaler(X)
    X_pca, pca = fit_pca(
        X_scaled,
        n_components=args.n_components,
        random_state=args.random_state,
    )
    selection_results = save_pca_experiment_exports(
        X_scaled,
        args.random_state,
        args.n_clusters,
    )
    explained = float(pca.explained_variance_ratio_.sum())
    print(f"      PCA retained {explained:.2%} of total feature variance across {args.n_components} components.")
    print("      PCA alternatives evaluated and saved to reports/model_selection.csv.")

    print("\n[5/8] Fitting KMeans and Gaussian Mixture Models...")
    kmeans_model, kmeans_labels = fit_kmeans(
        X_pca,
        args.n_clusters,
        random_state=args.random_state,
    )
    gmm_model, gmm_raw_labels = fit_gmm(
        X_pca,
        args.n_clusters,
        random_state=args.random_state,
    )
    gmm_raw_probabilities = gmm_model.predict_proba(X_pca)
    gmm_labels, gmm_probabilities, component_to_kmeans, agreement = align_gmm_to_kmeans(
        kmeans_labels,
        gmm_raw_labels,
        gmm_raw_probabilities,
    )
    print(f"      KMeans / GMM best component-to-cluster alignment: {agreement:.1%} agreement.")

    print("\n[6/8] Evaluating clustering quality...")
    kmeans_metrics = clustering_metrics(X_pca, kmeans_labels)
    gmm_metrics = clustering_metrics(X_pca, gmm_labels)
    gmm_metrics["aic"] = float(gmm_model.aic(X_pca))
    gmm_metrics["bic"] = float(gmm_model.bic(X_pca))
    metrics = {
        "kmeans": kmeans_metrics,
        "gmm": gmm_metrics,
        "pca": {
            "n_components": int(args.n_components),
            "explained_variance_ratio": [float(value) for value in pca.explained_variance_ratio_],
            "explained_variance_total": explained,
        },
        "alignment": {
            "gmm_component_to_kmeans_cluster": component_to_kmeans,
            "agreement": agreement,
        },
        "cluster_counts": {
            str(cluster): int(np.sum(kmeans_labels == cluster))
            for cluster in sorted(CLUSTER_LABELS)
        },
    }
    print(f"      KMeans silhouette: {kmeans_metrics['silhouette']:.4f}")
    print(f"      GMM silhouette:    {gmm_metrics['silhouette']:.4f}")

    print("\n[7/8] Saving the models and player-level analysis files...")
    exports = build_cluster_exports(
        metadata=metadata,
        features=X,
        pca_values=X_pca,
        scaled_values=pd.DataFrame(X_scaled, columns=features),
        kmeans_labels=kmeans_labels,
        gmm_labels=gmm_labels,
        gmm_probabilities=gmm_probabilities,
        kmeans_model=kmeans_model,
    )

    bundle = {
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans_model,
        "gmm": gmm_model,
        "features": features,
        "cluster_labels": CLUSTER_LABELS,
        "gmm_component_to_kmeans_cluster": component_to_kmeans,
        "n_clusters": args.n_clusters,
        "n_components": args.n_components,
        "random_state": args.random_state,
    }
    save_model(bundle, MODEL_DIR / "pipeline.joblib")
    # Keep individual files for compatibility with existing scripts.
    save_model(scaler, MODEL_DIR / "scaler.joblib")
    save_model(pca, MODEL_DIR / "pca.joblib")
    save_model(kmeans_model, MODEL_DIR / "kmeans.joblib")
    save_model(gmm_model, MODEL_DIR / "gmm.joblib")
    save_model(features, MODEL_DIR / "features.joblib")
    save_model(metrics, MODEL_DIR / "metrics.joblib")

    exports["players"].to_csv(PROCESSED_DIR / "player_playstyle_clusters.csv", index=False)
    exports["pca"].to_csv(PROCESSED_DIR / "pca_coordinates.csv", index=False)
    exports["profiles"].to_csv(PROCESSED_DIR / "cluster_profiles.csv", index=False)
    exports["representatives"].to_csv(PROCESSED_DIR / "representative_players.csv", index=False)
    exports["processed"].to_csv(PROCESSED_DIR / "players_processed.csv", index=False)
    exports["processed_with_name"].to_csv(PROCESSED_DIR / "players_processed_with_name.csv", index=False)

    with (REPORT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    metadata_record = {
        "project": "ScoutLens",
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": data_path.name,
        "source_rows": int(len(raw_df)),
        "training_rows": int(len(X)),
        "feature_count": int(len(features)),
        "features": features,
        "min_appearances": int(args.min_appearances),
        "n_components": int(args.n_components),
        "n_clusters": int(args.n_clusters),
        "random_state": int(args.random_state),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }
    with (MODEL_DIR / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata_record, file, indent=2)

    print("\n[8/8] Training complete.")
    print(f"      Model bundle: {MODEL_DIR / 'pipeline.joblib'}")
    print(f"      Player results: {PROCESSED_DIR / 'player_playstyle_clusters.csv'}")
    print(f"      PCA variance retained: {explained:.2%}")
    print("      KMeans cluster counts:")
    for cluster_id, label in CLUSTER_LABELS.items():
        count = int(np.sum(kmeans_labels == cluster_id))
        print(f"        {cluster_id} | {label:<25} {count:>4} players")
    return metrics


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()
