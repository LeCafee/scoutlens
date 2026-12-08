# ScoutLens Model Card

## Overview

ScoutLens is an unsupervised player profiling project. It groups outfield player records by similarities across 42 engineered statistical features from the 2024/25 season.

## Intended use

- Explore statistical similarities between player records.
- Compare different player profiles and GMM membership distributions.
- Support learning, portfolio demonstration, and exploratory football analysis.

## Out-of-scope use

- Making recruitment, contract, transfer, or player-selection decisions without independent review.
- Treating a cluster label as a definitive tactical position or quality rating.
- Predicting future performance, injury risk, or match outcomes.

## Data

The included source CSV contains 2,854 player records from five European leagues. The current preprocessing retains 1,346 outfield records with at least 20 appearances. Goalkeepers are excluded.

The original project notebook attributes the dataset to the Football Players Stats (2024–2025) Kaggle dataset by Hubert Sidorowicz, sourced from FBref. Confirm the source's license and redistribution terms before public redistribution.

## Features and preprocessing

The model uses 42 numerical indicators grouped into progression and discipline, shooting, passing, chance creation, defending, and possession. Several features are ratios or per-90 measures. Undefined ratios are set to zero, as are missing numeric values. A `StandardScaler` is fit on the training dataset before PCA.

## Model architecture

1. `StandardScaler` on 42 engineered features.
2. PCA with six components (59.40% cumulative explained variance).
3. KMeans with five clusters, `random_state=42`, and `n_init="auto"`.
4. Gaussian Mixture Model with five full-covariance components and `random_state=42`.
5. Hungarian maximum-overlap matching to align GMM components with KMeans cluster IDs for named probability output.

## Evaluation

| Metric | KMeans | GMM |
|---|---:|---:|
| Silhouette | 0.2306 | 0.1917 |
| Davies–Bouldin | 1.5136 | 1.7375 |
| Calinski–Harabasz | 392.49 | 327.70 |
| AIC | — | 30,344.72 |
| BIC | — | 31,068.20 |

The aligned GMM hard assignments agree with KMeans assignments on 74.74% of records. All reported scores are internal or relative clustering diagnostics, not supervised accuracy measures.

A dimensionality experiment compares 2, 6, 18, 22, and 28 PCA components. Two components yield higher silhouette scores (KMeans 0.3745; GMM 0.3590) but retain only 37.85% of variance. The selected six-component baseline retains 59.40% (KMeans 0.2306; GMM 0.1929) as a balance between separation and representation breadth, not as a proven optimum. The comparison is stored in `reports/model_selection.csv`. GMM model-selection experiments use ten initializations; the final production GMM is trained separately.

## Known limitations and potential sources of bias

- The model reflects one season and five leagues only.
- The appearance threshold can retain low-minute substitutes; per-90 statistics and ratios may therefore be noisy.
- Team tactics, possession share, player role, league strength, and teammate quality can influence individual statistics.
- Some cluster identities are broad statistical summaries. Players can have multiple responsibilities that are not represented by a single label.
- There is no expert-labelled validation set or prospective evaluation.
- Zero imputation for undefined ratios is simple and reproducible but can make structurally missing values indistinguishable from genuine zero activity.

## Human oversight

Use video, match context, role-specific analysis, and qualified scouting judgment before making any football decision. The app should be treated as an exploration interface, not an automated recruitment recommendation system.

## Reproducibility

Run `python train.py` from the project root. Configuration, package versions, ordered features, and training metadata are saved in `models/model_metadata.json`.
