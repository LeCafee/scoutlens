# ScoutLens — Football Player Playstyle Intelligence

**ScoutLens** is an end-to-end football analytics project that uses unsupervised machine learning to group outfield players by statistical playstyle. It combines a reproducible feature-engineering and clustering pipeline with an interactive Streamlit scouting dashboard.

The project is designed as a decision-support and exploration tool. Its clusters are statistical archetypes, not definitive tactical roles or scouting judgments.

## What the project does

- **Player data processing:** filters goalkeeper records and players with fewer than 20 appearances from the supplied 2024/25 dataset.
- **Feature engineering:** constructs 42 indicators covering progression, shooting, passing, chance creation, defending, and possession.
- **Dimensionality reduction:** standardizes the feature matrix and applies PCA with six components.
- **Dual clustering:** fits KMeans for one hard assignment per player and a Gaussian Mixture Model (GMM) for soft membership probabilities.
- **Cluster interpretation:** profiles each cluster using standardized feature means and identifies representative players nearest to each KMeans centroid.
- **Interactive scouting app:** lets users inspect real player records, compare players, explore playstyle groups, and view model methodology and evaluation.
- **Reproducible exports:** saves model artifacts, player-level assignments, PCA coordinates, cluster profiles, representatives, and training metadata from one training run.

## Dashboard

Launch the application with:

```bash
streamlit run app/streamlit_app.py
```

The dashboard has four main sections:

1. **Player scout** — filter players by competition and position, inspect the KMeans archetype, view GMM probabilities, review statistics, and find nearest neighbours in PCA space.
2. **Compare players** — compare the GMM membership distributions and selected statistics of two to four players.
3. **Playstyle explorer** — inspect cluster sizes, standardized feature signatures, position mix, representative players, and a two-component PCA visualization.
4. **Methodology** — review the training configuration, PCA variance, internal clustering metrics, and known limitations.

## Current model snapshot

The committed artifacts were generated from the included CSV using the configuration below.

| Item | Result |
|---|---:|
| Raw player records | 2,854 |
| Records after filtering | 1,346 |
| Competitions | 5 European leagues |
| Engineered features | 42 |
| PCA components | 6 |
| Variance retained by PCA | **59.40%** |
| KMeans clusters | 5 |
| GMM components | 5 |
| GMM-to-KMeans hard-assignment agreement after label alignment | 74.74% |

### Cluster sizes

| Cluster | Data-derived playstyle label | Players |
|---:|---|---:|
| 0 | Ball-Winning Progressor | 223 |
| 1 | Defensive Stopper | 269 |
| 2 | Penalty-Box Forward | 313 |
| 3 | Creative Ball-Carrier | 220 |
| 4 | Attacking Fullback | 321 |

The six PCA components explain 59.40% of the variance (23.99%, 13.86%, 7.15%, 5.55%, 4.77%, and 4.09%, respectively). This is the measured result from the committed pipeline; it replaces earlier documentation that reported a different variance figure. The engineered `Corner-to-Cross Ratio` is explicitly named as a ratio, not a percentage, because a few player records have more corner kicks than recorded crosses.

### Internal clustering evaluation

| Model | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | AIC ↓ | BIC ↓ |
|---|---:|---:|---:|---:|---:|
| KMeans | 0.2306 | 1.5136 | 392.49 | — | — |
| GMM | 0.1917 | 1.7375 | 327.70 | 30,344.72 | 31,068.20 |

These are **internal clustering metrics**, not classification accuracy. They assess cluster geometry and do not establish that the discovered groups are tactically correct or useful to a professional scouting department. KMeans has the stronger silhouette and Davies–Bouldin results in this run; GMM provides the additional benefit of probabilistic membership.

### PCA model-selection trade-off

The training script also compares five PCA settings using the same five-cluster configuration. The comparison shows why the selected six-component baseline should be treated as a design trade-off rather than the configuration with the strongest cluster separation:

| PCA configuration | Components | Variance retained | KMeans silhouette | GMM silhouette* |
|---|---:|---:|---:|---:|
| 2 components | 2 | 37.85% | **0.3745** | 0.3590 |
| 6 components (selected) | 6 | 59.40% | 0.2306 | 0.1929 |
| 85% variance | 18 | 86.02% | 0.1310 | 0.0779 |
| 90% variance | 22 | 90.81% | 0.1190 | 0.0916 |
| 95% variance | 28 | 95.50% | 0.1107 | 0.0820 |

*GMM model-selection scores use ten initializations; the final production GMM artifact uses the documented production training configuration. Silhouette values from different dimensionalities should be interpreted cautiously because the geometry changes with the PCA space. The two-component setting has the highest silhouette values but retains only 37.85% of the original feature variance. Six components were retained as the project baseline to represent a broader portion of the engineered feature space while preserving continuity with the original analysis. This choice is not evidence that six components are universally optimal. The full experiment is saved in `reports/model_selection.csv` and displayed in the dashboard.

GMM component IDs are arbitrary and do not inherently correspond to KMeans cluster IDs. ScoutLens therefore uses a maximum-overlap assignment (Hungarian algorithm) to align GMM components with the named KMeans taxonomy before exporting probabilities. The 74.74% figure is the agreement between the aligned GMM hard assignments and KMeans assignments, not a model accuracy score.

## Installation

Use Python 3.11 or newer. The core model artifacts were generated with the pinned NumPy, pandas, SciPy, scikit-learn, and joblib versions in `requirements.txt`; Streamlit is constrained to a compatible 1.x release.

```bash
git clone https://github.com/LeCafee/scoutlens.git
cd scoutlens

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Re-train the models

From the project root:

```bash
python train.py
```

Optional configuration:

```bash
python train.py --min-appearances 20 --n-components 6 --n-clusters 5 --random-state 42
```

The training script resolves the default dataset relative to the project folder, so it can be launched from another working directory as well. It writes the following outputs:

- `models/pipeline.joblib` — complete model bundle used by the app.
- `models/scaler.joblib`, `pca.joblib`, `kmeans.joblib`, `gmm.joblib` — individual model artifacts.
- `models/features.joblib` — ordered 42-feature model schema.
- `models/model_metadata.json` — configuration and library versions used to train the artifacts.
- `reports/metrics.json` — evaluation metrics and cluster counts.
- `reports/model_selection.csv` — PCA dimensionality and clustering-metric comparison across five configurations.
- `data/processed/player_playstyle_clusters.csv` — player metadata, raw engineered statistics, cluster assignments, and GMM probabilities.
- `data/processed/pca_coordinates.csv` — six-dimensional PCA coordinates and assignments.
- `data/processed/cluster_profiles.csv` — standardized cluster feature means.
- `data/processed/representative_players.csv` — ten nearest-to-centroid examples per KMeans cluster.
- `data/processed/players_processed.csv` and `players_processed_with_name.csv` — standardized features for notebook analysis.

All player-level outputs and model artifacts are created during the same run to prevent mismatched predictions and labels.

## Notebooks

The notebooks preserve the exploratory workflow: EDA and preprocessing, PCA experiments, KMeans and GMM selection, final evaluation, and cluster interpretation. `python train.py` is the canonical reproducible pipeline. To reproduce the notebook workflow, open Jupyter from either the project root or `notebooks/`, then run notebooks 01–05 in order; notebook 05 writes `notebook_cluster_evaluation.csv`, which notebook 06 reads. Notebook 07 explores PCA component loadings. The notebooks resolve project data paths from either supported working directory and their saved outputs are cleared so results are regenerated when run.

## Repository structure

```text
scoutlens/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   │   └── players_data-2024_2025.csv
│   └── processed/
│       ├── player_playstyle_clusters.csv
│       ├── pca_coordinates.csv
│       ├── cluster_profiles.csv
│       ├── representative_players.csv
│       └── ...
├── models/
│   ├── pipeline.joblib
│   ├── model_metadata.json
│   └── ...
├── notebooks/
│   └── 01_eda_data_preprocessing.ipynb ... 07_pca_analysis.ipynb
├── reports/
│   ├── metrics.json
│   ├── model_card.md
│   ├── evaluation_report.md
|   └── model_selection.csv
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── utils/
├── train.py
└── requirements.txt
```

## Data source and assumptions

The original project notebook identifies the source as the **Football Players Stats (2024–2025)** Kaggle dataset by Hubert Sidorowicz, sourced from FBref. The raw CSV is included under `data/raw/`. Check the dataset's current license and redistribution terms before publishing or redistributing the raw data in a public repository.

The preprocessing currently:

- excludes goalkeeper records because their statistical responsibilities differ from outfield players;
- keeps players with at least 20 appearances;
- converts undefined ratios and missing numeric feature values to zero;
- standardizes all 42 engineered features before PCA and clustering.

## Limitations and next steps

- **Minutes played:** 20 appearances does not guarantee a sufficiently large minutes sample. A future experiment should compare minimum-minute thresholds and report sensitivity.
- **Context:** the current model does not explicitly adjust for team possession, league strength, tactical system, or position-specific baselines.
- **Validation:** there are no expert scouting labels. Cluster quality is assessed internally and interpreted from statistical profiles.
- **Temporal robustness:** the model uses one season. Multi-season stability and out-of-season assignment should be evaluated before drawing stronger conclusions.
- **Further product work:** position-aware comparisons, percentile-based reports, player similarity filters, and multi-season tracking are natural extensions.
