"""ScoutLens interactive football player scouting dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.cluster_labels import (  # noqa: E402
    CLUSTER_DESCRIPTIONS,
    CLUSTER_LABELS,
    CLUSTER_PROFILE_FEATURES,
)

MODEL_DIR = ROOT_DIR / "models"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "reports"
PLAYER_DATA_PATH = PROCESSED_DIR / "player_playstyle_clusters.csv"
PCA_DATA_PATH = PROCESSED_DIR / "pca_coordinates.csv"
PROFILE_PATH = PROCESSED_DIR / "cluster_profiles.csv"
REPRESENTATIVES_PATH = PROCESSED_DIR / "representative_players.csv"
METRICS_PATH = REPORT_DIR / "metrics.json"
MODEL_SELECTION_PATH = REPORT_DIR / "model_selection.csv"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

FEATURE_GROUPS = {
    "Progression & Discipline": ["CrdY", "CrdR", "PrgC", "PrgP", "PrgR", "PrgDist%"],
    "Shooting & Finishing": ["Sh/90", "G/Sh", "Dist", "npxG/Sh", "np:G-xG"],
    "Passing & Distribution": ["Cmp%", "CrsPA", "Crs/90", "Corner-to-Cross Ratio", "Inswing%", "xA/90", "xA per PPA", "TB", "Sw"],
    "Chance Creation": ["SCA90", "GCA90", "GCA per SCA", "TO", "Fld", "Def"],
    "Defending": ["TklW", "Att 3rd", "Tkl%", "Lost", "Int", "Clr", "Err", "Def3rd%"],
    "Possession & Carrying": ["Succ%", "Tkld%", "Carries per Touch", "Rec per Touch", "Att Pen/90", "CPA per Box Touch", "Mis/90", "Dis Ratio"],
}

st.set_page_config(
    page_title="ScoutLens | Player Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.7rem; padding-bottom: 2.5rem; max-width: 1450px;}
      [data-testid="stMetric"] {background: rgba(128,128,128,0.08); padding: 14px 16px; border-radius: 12px;}
      div[data-testid="stCaptionContainer"] {opacity: 0.82;}
      .scoutlens-kicker {font-size: 0.78rem; letter-spacing: 0.16em; text-transform: uppercase; opacity: 0.68; font-weight: 700;}
      .scoutlens-note {padding: 12px 15px; border-left: 3px solid #c5a45d; background: rgba(128,128,128,0.08); border-radius: 5px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle() -> dict:
    path = MODEL_DIR / "pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError("Model bundle not found. Run `python train.py` from the project folder first.")
    return joblib.load(path)


@st.cache_data
def load_player_data() -> pd.DataFrame:
    if not PLAYER_DATA_PATH.exists():
        raise FileNotFoundError("Player analysis file not found. Run `python train.py` to generate it.")
    return pd.read_csv(PLAYER_DATA_PATH)


@st.cache_data
def load_pca_data() -> pd.DataFrame:
    if not PCA_DATA_PATH.exists():
        raise FileNotFoundError("PCA coordinates not found. Run `python train.py` to generate them.")
    return pd.read_csv(PCA_DATA_PATH)


@st.cache_data
def load_cluster_profiles() -> pd.DataFrame:
    return pd.read_csv(PROFILE_PATH)


@st.cache_data
def load_representatives() -> pd.DataFrame:
    return pd.read_csv(REPRESENTATIVES_PATH)


@st.cache_data
def load_metrics() -> dict:
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_model_selection() -> pd.DataFrame:
    return pd.read_csv(MODEL_SELECTION_PATH)


@st.cache_data
def load_metadata() -> dict:
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def predict_player(player: pd.Series, bundle: dict) -> dict:
    """Run the saved preprocessing and both clustering models for one player."""
    feature_names = bundle["features"]
    input_frame = pd.DataFrame(
        [[float(player[name]) for name in feature_names]],
        columns=feature_names,
    )
    scaled = bundle["scaler"].transform(input_frame)
    reduced_values = bundle["pca"].transform(scaled)
    reduced = pd.DataFrame(
        reduced_values,
        columns=[f"PC{index + 1}" for index in range(bundle["n_components"])],
    )

    kmeans_cluster = int(bundle["kmeans"].predict(reduced)[0])
    raw_probabilities = bundle["gmm"].predict_proba(reduced)[0]
    component_mapping = bundle["gmm_component_to_kmeans_cluster"]
    aligned_probabilities = np.zeros(len(CLUSTER_LABELS), dtype=float)
    for component_id, kmeans_id in component_mapping.items():
        aligned_probabilities[int(kmeans_id)] = raw_probabilities[int(component_id)]

    gmm_cluster = int(np.argmax(aligned_probabilities))
    return {
        "kmeans_cluster": kmeans_cluster,
        "gmm_cluster": gmm_cluster,
        "probabilities": aligned_probabilities,
        "pca_coordinates": reduced_values[0],
    }


def player_display_name(player: pd.Series) -> str:
    return str(player["Player_Label"])


def render_probability_chart(probabilities: np.ndarray, height: int = 300) -> None:
    chart_df = pd.DataFrame({
        "Playstyle": [CLUSTER_LABELS[index] for index in range(len(probabilities))],
        "Probability": probabilities * 100,
    }).sort_values("Probability", ascending=True)
    fig = px.bar(
        chart_df,
        x="Probability",
        y="Playstyle",
        orientation="h",
        text=chart_df["Probability"].map(lambda value: f"{value:.1f}%"),
        labels={"Probability": "Membership probability (%)", "Playstyle": ""},
        title="GMM playstyle membership",
    )
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=55, b=10),
        xaxis=dict(range=[0, 100], ticksuffix="%"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_page_header() -> None:
    st.markdown('<div class="scoutlens-kicker">Football analytics · 2024/25 season</div>', unsafe_allow_html=True)
    st.title("ScoutLens")
    st.markdown(
        "Explore data-driven player archetypes, compare hybrid playstyles, and find statistically similar players."
    )


def render_player_scout(players: pd.DataFrame, pca_data: pd.DataFrame, bundle: dict) -> None:
    st.subheader("Player scout")
    st.caption("Select a player record from the five-league dataset to inspect the model's two complementary assignments.")

    left, right = st.columns([1.1, 2.1])
    with left:
        leagues = sorted(players["Comp"].dropna().astype(str).unique())
        selected_leagues = st.multiselect("Competition", leagues, default=leagues)
        position_options = ["DF", "MF", "FW"]
        selected_positions = st.multiselect("Position group", position_options, default=position_options)

        filtered = players[players["Comp"].isin(selected_leagues)].copy()
        if selected_positions:
            filtered = filtered[
                filtered["Pos"].astype(str).apply(
                    lambda value: bool(set(value.split(",")) & set(selected_positions))
                )
            ]
        if filtered.empty:
            st.warning("No player records match these filters. Expand the competition or position selections.")
            return

        selected_id = st.selectbox(
            "Player",
            options=filtered["Player_ID"].tolist(),
            format_func=lambda player_id: player_display_name(
                filtered.loc[filtered["Player_ID"].eq(player_id)].iloc[0]
            ),
        )

    selected = players.loc[players["Player_ID"].eq(selected_id)].iloc[0]
    prediction = predict_player(selected, bundle)
    pca_row = pca_data.loc[pca_data["Player_ID"].eq(selected_id)].iloc[0]

    with right:
        st.markdown(f"### {selected['Player']}")
        st.markdown(
            f"**{selected['Squad']}** · {selected['Comp']} · {selected['Pos']} · "
            f"{selected['Nation']}"
        )
        meta_cols = st.columns(4)
        meta_cols[0].metric("Age", f"{selected['Age']:.0f}" if pd.notna(selected["Age"]) else "—")
        meta_cols[1].metric("Appearances", f"{selected['MP']:.0f}")
        meta_cols[2].metric("Minutes", f"{selected['Min']:,.0f}")
        meta_cols[3].metric("90-minute matches", f"{selected['90s']:.1f}")

    st.divider()
    result_cols = st.columns([1, 1, 1.7])
    with result_cols[0]:
        cluster_id = prediction["kmeans_cluster"]
        st.metric("KMeans archetype", f"Cluster {cluster_id}")
        st.markdown(f"**{CLUSTER_LABELS[cluster_id]}**")
        st.caption(CLUSTER_DESCRIPTIONS[cluster_id])
    with result_cols[1]:
        gmm_id = prediction["gmm_cluster"]
        st.metric("GMM strongest style", f"{prediction['probabilities'][gmm_id] * 100:.1f}%")
        st.markdown(f"**{CLUSTER_LABELS[gmm_id]}**")
        st.caption("GMM allows a player to have meaningful membership across multiple styles.")
    with result_cols[2]:
        render_probability_chart(prediction["probabilities"], height=260)

    similar = pca_data.copy()
    pc_columns = [f"PC{i + 1}" for i in range(bundle["n_components"])]
    player_vector = pca_row[pc_columns].to_numpy(dtype=float)
    matrix = similar[pc_columns].to_numpy(dtype=float)
    similar["Similarity_Distance"] = np.linalg.norm(matrix - player_vector, axis=1)
    similar = similar.loc[similar["Player_ID"].ne(selected_id)].nsmallest(6, "Similarity_Distance")

    detail_tab, similar_tab = st.tabs(["Player statistics", "Similar player records"])
    with detail_tab:
        feature_group = st.selectbox("Statistic group", list(FEATURE_GROUPS), key="player_feature_group")
        selected_features = [feature for feature in FEATURE_GROUPS[feature_group] if feature in bundle["features"]]
        stats = pd.DataFrame({
            "Statistic": selected_features,
            "Value": [float(selected[feature]) for feature in selected_features],
        })
        st.dataframe(stats, hide_index=True, use_container_width=True)
    with similar_tab:
        st.caption("Nearest neighbours are calculated by Euclidean distance in the six-dimensional PCA space used for clustering.")
        st.dataframe(
            similar[["Player", "Squad", "Comp", "Pos", "KMeans_Playstyle", "Similarity_Distance"]]
            .rename(columns={"KMeans_Playstyle": "Playstyle", "Similarity_Distance": "PCA distance"}),
            hide_index=True,
            use_container_width=True,
        )


def render_player_comparison(players: pd.DataFrame) -> None:
    st.subheader("Player comparison")
    st.caption("Compare the GMM membership profiles of two to four players. This highlights similarities and hybrid role differences.")
    default_players = players["Player_ID"].head(min(2, len(players))).tolist()
    selected_ids = st.multiselect(
        "Choose player records",
        options=players["Player_ID"].tolist(),
        default=default_players,
        max_selections=4,
        format_func=lambda player_id: player_display_name(
            players.loc[players["Player_ID"].eq(player_id)].iloc[0]
        ),
    )
    if len(selected_ids) < 2:
        st.info("Select at least two players to compare their playstyle profiles.")
        return

    selected = players[players["Player_ID"].isin(selected_ids)].copy()
    probability_columns = [f"GMM - {label} (%)" for label in CLUSTER_LABELS.values()]
    long = selected.melt(
        id_vars=["Player_Label"],
        value_vars=probability_columns,
        var_name="Playstyle",
        value_name="Probability",
    )
    long["Playstyle"] = long["Playstyle"].str.replace("GMM - ", "", regex=False).str.replace(" (%)", "", regex=False)
    figure = px.bar(
        long,
        x="Player_Label",
        y="Probability",
        color="Playstyle",
        barmode="group",
        labels={"Player_Label": "Player", "Probability": "Membership (%)"},
        title="Playstyle probability comparison",
    )
    figure.update_layout(height=430, margin=dict(l=10, r=10, t=55, b=10), legend_title="")
    st.plotly_chart(figure, use_container_width=True)

    st.markdown("#### Player context")
    context_columns = ["Player", "Squad", "Comp", "Pos", "Age", "MP", "Min", "KMeans_Playstyle", "GMM_Playstyle"]
    st.dataframe(selected[context_columns].rename(columns={"KMeans_Playstyle": "KMeans style", "GMM_Playstyle": "GMM leading style"}), hide_index=True, use_container_width=True)

    feature_group = st.selectbox("Compare statistics", list(FEATURE_GROUPS), key="compare_feature_group")
    feature_columns = [name for name in FEATURE_GROUPS[feature_group] if name in selected.columns]
    st.dataframe(
        selected[["Player_Label", *feature_columns]].set_index("Player_Label").T.rename_axis("Statistic").reset_index(),
        hide_index=True,
        use_container_width=True,
    )


def render_playstyle_explorer(
    players: pd.DataFrame,
    pca_data: pd.DataFrame,
    profiles: pd.DataFrame,
    representatives: pd.DataFrame,
) -> None:
    st.subheader("Playstyle explorer")
    selected_cluster = st.selectbox(
        "Select a playstyle",
        options=list(CLUSTER_LABELS),
        format_func=lambda cluster_id: f"{CLUSTER_LABELS[cluster_id]} · Cluster {cluster_id}",
    )
    label = CLUSTER_LABELS[selected_cluster]
    cluster_players = players[players["KMeans"].eq(selected_cluster)]
    count = len(cluster_players)
    cluster_profile = profiles.loc[profiles["KMeans"].eq(selected_cluster)].iloc[0]

    st.markdown(f"### {label}")
    st.write(CLUSTER_DESCRIPTIONS[selected_cluster])
    metric_cols = st.columns(3)
    metric_cols[0].metric("Players", f"{count:,}")
    metric_cols[1].metric("Share of dataset", f"{count / len(players):.1%}")
    leading_position = cluster_players["Pos"].value_counts().index[0]
    metric_cols[2].metric("Most common listed position", leading_position)

    st.markdown("#### Statistical signature")
    feature_names = [name for name in CLUSTER_PROFILE_FEATURES if name in profiles.columns]
    values = pd.DataFrame({
        "Feature": feature_names,
        "Mean z-score": [float(cluster_profile[name]) for name in feature_names],
    }).sort_values("Mean z-score")
    values["Direction"] = np.where(values["Mean z-score"] >= 0, "Above dataset average", "Below dataset average")
    figure = px.bar(
        values,
        x="Mean z-score",
        y="Feature",
        color="Direction",
        orientation="h",
        title="Cluster average versus the full player dataset",
        labels={"Mean z-score": "Standard deviations from dataset mean", "Feature": ""},
    )
    figure.update_layout(height=430, margin=dict(l=10, r=10, t=55, b=10), legend_title="")
    st.plotly_chart(figure, use_container_width=True)

    position_mix = (
        cluster_players["Pos"].value_counts().head(8).rename_axis("Position").reset_index(name="Players")
    )
    pos_col, rep_col = st.columns([1, 1.5])
    with pos_col:
        st.markdown("#### Listed positions")
        pos_chart = px.bar(position_mix, x="Players", y="Position", orientation="h")
        pos_chart.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
        st.plotly_chart(pos_chart, use_container_width=True)
    with rep_col:
        st.markdown("#### Representative player records")
        sample = representatives[representatives["KMeans"].eq(selected_cluster)].sort_values("Representative_Rank")
        st.caption("Players nearest to the KMeans centroid in PCA space; these are statistical examples, not expert endorsements.")
        st.dataframe(
            sample[["Player", "Squad", "Comp", "Pos", "Centroid_Distance"]],
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("#### Player distribution in PCA space")
    st.caption("The model clusters in six dimensions. This chart shows only the first two principal components for visual exploration.")
    scatter = px.scatter(
        pca_data,
        x="PC1",
        y="PC2",
        color="KMeans_Playstyle",
        hover_name="Player",
        hover_data=["Squad", "Comp", "Pos"],
        opacity=0.68,
        title="Outfield player records projected onto PC1 and PC2",
    )
    scatter.update_layout(height=560, legend_title="Playstyle", margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(scatter, use_container_width=True)


def render_methodology(metrics: dict, metadata: dict, bundle: dict, model_selection: pd.DataFrame) -> None:
    st.subheader("Methodology & model evaluation")
    st.caption("ScoutLens uses unsupervised clustering. Internal clustering scores describe geometric separation; they are not prediction accuracy or proof of scouting validity.")

    pca = metrics["pca"]
    kmeans = metrics["kmeans"]
    gmm = metrics["gmm"]
    top_metrics = st.columns(4)
    top_metrics[0].metric("Player records", f"{metadata['training_rows']:,}")
    top_metrics[1].metric("Engineered features", str(metadata["feature_count"]))
    top_metrics[2].metric("PCA components", str(metadata["n_components"]))
    top_metrics[3].metric("Variance retained", f"{pca['explained_variance_total']:.1%}")

    st.markdown("#### Internal evaluation")
    evaluation = pd.DataFrame([
        {"Model": "KMeans", "Silhouette (higher is better)": kmeans["silhouette"], "Davies–Bouldin (lower is better)": kmeans["davies_bouldin"], "Calinski–Harabasz (higher is better)": kmeans["calinski_harabasz"], "AIC": np.nan, "BIC": np.nan},
        {"Model": "GMM", "Silhouette (higher is better)": gmm["silhouette"], "Davies–Bouldin (lower is better)": gmm["davies_bouldin"], "Calinski–Harabasz (higher is better)": gmm["calinski_harabasz"], "AIC": gmm["aic"], "BIC": gmm["bic"]},
    ])
    st.dataframe(evaluation, hide_index=True, use_container_width=True)

    variance_df = pd.DataFrame({
        "Component": [f"PC{index + 1}" for index in range(len(pca["explained_variance_ratio"]))],
        "Explained variance": pca["explained_variance_ratio"],
    })
    variance_df["Cumulative variance"] = variance_df["Explained variance"].cumsum()
    variance_chart = px.bar(
        variance_df,
        x="Component",
        y="Explained variance",
        title="Variance explained by each principal component",
        text=variance_df["Explained variance"].map(lambda value: f"{value:.1%}"),
    )
    variance_chart.update_layout(height=350, yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(variance_chart, use_container_width=True)

    st.markdown("#### PCA configuration trade-off")
    st.caption("The two-component experiment has higher silhouette scores but retains less variance. The six-component configuration is the project's selected baseline for a broader representation; this is a trade-off, not proof that six components are universally optimal.")
    selection_view = model_selection.rename(columns={
        "PCA setting": "PCA configuration",
        "Variance explained": "Variance retained",
        "KMeans silhouette": "KMeans silhouette",
        "GMM silhouette (10 initializations)": "GMM silhouette (10 starts)",
    }).copy()
    st.dataframe(selection_view, hide_index=True, use_container_width=True)

    with st.expander("Training configuration and feature schema"):
        st.json({
            "minimum_appearances": metadata["min_appearances"],
            "clusters": metadata["n_clusters"],
            "PCA components": metadata["n_components"],
            "random_state": metadata["random_state"],
            "scikit-learn version": metadata["scikit_learn_version"],
            "GMM-to-KMeans component mapping": bundle["gmm_component_to_kmeans_cluster"],
            "features": bundle["features"],
        })

    st.markdown("#### Methodology")
    st.markdown(
        "1. Remove goalkeeper records and players with fewer than 20 appearances.\n"
        "2. Engineer 42 indicators covering progression, shooting, passing, creation, defending, and possession.\n"
        "3. Standardize the features and project them onto six principal components.\n"
        "4. Fit five-cluster KMeans and a five-component Gaussian Mixture Model.\n"
        "5. Align the unordered GMM component IDs to the KMeans playstyle taxonomy using maximum assignment overlap.\n"
        "6. Evaluate both partitions with internal clustering metrics and interpret clusters using standardized feature profiles."
    )

    st.markdown("#### Important limitations")
    st.markdown(
        "- The source contains 2024/25 player statistics from five European leagues; these results should not be treated as current-season form.\n"
        "- The 20-appearance filter does not guarantee a large minutes sample. Per-90 and ratio metrics can still be noisy for low-minute players.\n"
        "- Clusters are statistical archetypes, not verified tactical roles. They have not been validated by coaches or professional scouts.\n"
        "- Player statistics are affected by team style, league strength, position, teammates, and role. The current model does not explicitly adjust for these factors.\n"
        "- Internal metrics cannot establish real-world scouting usefulness; external validation and multi-season testing are future work."
    )


def main() -> None:
    render_page_header()
    try:
        players = load_player_data()
        pca_data = load_pca_data()
        profiles = load_cluster_profiles()
        representatives = load_representatives()
        bundle = load_model_bundle()
        metrics = load_metrics()
        model_selection = load_model_selection()
        metadata = load_metadata()
    except (FileNotFoundError, KeyError, ValueError) as error:
        st.error(str(error))
        st.info("From the project root, run `python train.py`, then restart the Streamlit app.")
        st.stop()

    st.sidebar.markdown("## ScoutLens")
    st.sidebar.caption("Player playstyle intelligence")
    st.sidebar.metric("Players in dataset", f"{len(players):,}")
    st.sidebar.metric("Leagues", str(players["Comp"].nunique()))
    st.sidebar.divider()
    st.sidebar.caption("The analysis uses the 2024/25 season data included in this repository.")

    player_tab, compare_tab, playstyle_tab, methodology_tab = st.tabs([
        "Player scout", "Compare players", "Playstyle explorer", "Methodology",
    ])
    with player_tab:
        render_player_scout(players, pca_data, bundle)
    with compare_tab:
        render_player_comparison(players)
    with playstyle_tab:
        render_playstyle_explorer(players, pca_data, profiles, representatives)
    with methodology_tab:
        render_methodology(metrics, metadata, bundle, model_selection)

    st.divider()
    st.markdown(
        '<div class="scoutlens-note"><strong>Decision-support disclaimer:</strong> '
        "ScoutLens surfaces statistical similarities and playstyle tendencies. It does not replace video analysis, contextual scouting, or expert judgment.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
