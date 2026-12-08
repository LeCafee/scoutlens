# ScoutLens Evaluation Snapshot

## Dataset

The supplied CSV contains 2,854 records and 267 columns. After excluding goalkeepers and records with fewer than 20 appearances, 1,346 outfield player records remain across five competitions.

## Dimensionality reduction

PCA retains six components. The cumulative variance explained is **59.40%**:

| Component | Explained variance |
|---|---:|
| PC1 | 23.99% |
| PC2 | 13.86% |
| PC3 | 7.15% |
| PC4 | 5.55% |
| PC5 | 4.77% |
| PC6 | 4.09% |

## Cluster distribution

| Cluster | Playstyle | Records |
|---:|---|---:|
| 0 | Ball-Winning Progressor | 223 |
| 1 | Defensive Stopper | 269 |
| 2 | Penalty-Box Forward | 313 |
| 3 | Creative Ball-Carrier | 220 |
| 4 | Attacking Fullback | 321 |

## Internal metrics

| Model | Silhouette | Davies–Bouldin | Calinski–Harabasz |
|---|---:|---:|---:|
| KMeans | 0.2306 | 1.5136 | 392.49 |
| GMM | 0.1917 | 1.7375 | 327.70 |

GMM AIC is 30,344.72 and BIC is 31,068.20. The GMM component IDs are aligned to the KMeans taxonomy using maximum-overlap assignment; the aligned component predictions agree with KMeans on 74.74% of records.

## PCA configuration comparison

The training pipeline evaluates several PCA dimensionalities using five clusters. The results make the selection trade-off explicit:

| PCA setting | Components | Variance retained | KMeans silhouette | GMM silhouette (10 starts) |
|---|---:|---:|---:|---:|
| 2 components | 2 | 37.85% | 0.3745 | 0.3590 |
| 6 components (selected) | 6 | 59.40% | 0.2306 | 0.1929 |
| 85% variance | 18 | 86.02% | 0.1310 | 0.0779 |
| 90% variance | 22 | 90.81% | 0.1190 | 0.0916 |
| 95% variance | 28 | 95.50% | 0.1107 | 0.0820 |

The two-component setting has the highest silhouette scores but preserves substantially less variance. Six components are retained as the selected project baseline to capture a broader representation while preserving continuity with the original analysis. This is a trade-off, not a claim that six components are optimal. Silhouette values across different PCA spaces should also be interpreted cautiously. The GMM figures above use ten initializations for the model-selection experiment; the final deployed GMM is trained separately.

## Interpretation

KMeans has stronger internal separation metrics in this run. GMM provides soft membership probabilities that expose overlap between statistical profiles, which is useful for exploratory comparison. The five labels were assigned by interpreting cluster-level feature means and representative players; they are not ground-truth scouting labels.

The `Corner-to-Cross Ratio` is a ratio, not a percentage; three retained player records have values above 1 (maximum 1.80). The current results should be treated as exploratory. Further work should test other numbers of components and clusters, compare minutes thresholds, assess position-aware or league-normalized alternatives, and validate the profiles with expert review and additional seasons.
