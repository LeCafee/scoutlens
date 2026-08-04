# ⚽ ScoutLens v1: Football Playstyle Clustering 

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](app/streamlit_app.py)

**ScoutLens** is an end-to-end machine learning project designed to uncover football player playstyles using 2024/2025 player performance data.

---

## 🌟 Key Features

* **Advanced Feature Engineering**: Converts raw count metrics into per-90 normalizations, box-touch ratios, pass creation shares, and defensive pressure proportions.
* **PCA Dimensionality Reduction**: Reduces 43 correlated statistical indicators down to 6 core Principal Components retaining maximum variance.
* **Dual Clustering Pipeline**:
  * **KMeans Hard Clustering**: Groups players into 5 distinct playstyle archetypes.
  * **Gaussian Mixture Models (GMM)**: Computes soft assignment probability distributions across all playstyles to identify hybrid players.
* **Interactive Streamlit Dashboard**: Provides a demo of the gmm and kmean model.

---

## 🏷️ Playstyle Taxonomy

Based on cluster centroid profiling, ScoutLens categorizes players into 5 primary playstyles:

| Cluster | Playstyle Title | Primary Characteristics |
| :---: | :--- | :--- | :--- |
| **0** | **Ball-Winning Progressor** | High tackle volume, progressive passes, box-to-box movement 
| **1** | **Defensive Stopper** | Heavy clearance/interception counts, low progressive action 
| **2** | **Penalty-Box Forward** | High shot frequency, penalty area touches, non-penalty xG 
| **3** | **Creative Ball-Carrier** | High progressive carries, take-ons, shot-creating actions 
| **4** | **Attacking Fullback** | High cross volume, wing progression, overlapping movement

---

## 📂 Repository Structure

```
scoutlens/
├── app/
│   └── streamlit_app.py         # Streamlit web dashboard
├── data/
│   ├── raw/                      # Original raw player CSV dataset
│   └── processed/                # Processed feature matrices & cluster datasets
├── models/                       # Serialized trained model artifacts (.joblib)
├── notebooks/                    # Exploratory Jupyter Notebooks (01 to 06)
├── reports/                      # Reports folder to be added
│   ├── figures/                  # Visualization figures (to be added)
│   └── final_report.md           # Comprehensive clustering report (to be added)
├── src/                          # Modular Python source package
│   ├── data/                     # Ingestion & preprocessing
│   ├── features/                 # StandardScaler & Engineering
│   ├── models/                   # PCA, KMeans & GMM 
│   └── utils/                    # Helpers
├── train.py                      # End-to-end automated training pipeline
└── requirements.txt              # Project dependencies
```

---

## 🚀 Quick Start Guide

### 1. Installation & Environment Setup

Clone the repository and install requirements:

```bash
git clone https://github.com/your-username/scoutlens.git
cd scoutlens

# Create virtual environment
python -m venv myenv
source myenv/bin/activate  # On Windows: myenv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Training Pipeline

To execute data cleaning, feature engineering, PCA fitting, KMeans & GMM clustering, and save model artifacts to `models/`:

```bash
python train.py
```

### 3. Launch Streamlit Web Application

Launch the interactive player clustering dashboard:

```bash
streamlit run app/streamlit_app.py
```


---

## 📊 Analytics Methodology

1. **Preprocessing & Ratio Normalization**: Raw counts (e.g. total carries, passes) are converted into per-90 metrics, touch-share ratios, and efficiency percentages to neutralize team dominance and minutes-played bias.
2. **PCA Reduction**: 43 features are scaled using `StandardScaler` and projected onto 6 Principal Components explaining ~78.6% of overall statistical variance.
3. **Soft Membership Probabilities**: GMM soft clustering captures nuance in modern football where players carry out hybrid roles (e.g., inverted fullbacks or pressing forwards).

---

## 🚧 Project Status

**ScoutLens v1 is an early-stage release.**

The current version focuses on building and validating the core machine learning pipeline:
- Feature engineering and statistical normalization
- PCA-based dimensionality reduction
- KMeans and GMM clustering experiments
- Playstyle archetype discovery
- Initial Streamlit model demonstration

The project is actively being improved. Future versions may include:
- Better reporting structure
- More advanced player similarity search
- Position-aware clustering models
- Automated player reports
- Interactive visual analytics
- Improved cluster naming and interpretation
- Larger datasets across multiple seasons and leagues

The current playstyle labels are based on cluster profiling and statistical analysis rather than expert scouting validation, so they should be interpreted as **data-driven archetypes**, not definitive player roles.