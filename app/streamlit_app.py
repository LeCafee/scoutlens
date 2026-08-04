from pathlib import Path
import sys

import streamlit as st
import pandas as pd
import numpy as np
import joblib


# -------------------------
# Paths
# -------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

MODEL_DIR = ROOT_DIR / "models"



# -------------------------
# Editable cluster labels
# -------------------------

KMEANS_LABELS = {
    0: "Ball-Winning Progressor",
    1: "Defensive Stopper",
    2: "Penalty-Box Forward",
    3: "Creative Ball-Carrier",
    4: "Attacking Fullback"
}


GMM_LABELS = {
    0: "Ball-Winning Progressor",
    1: "Defensive Stopper",
    2: "Penalty-Box Forward",
    3: "Creative Ball-Carrier",
    4: "Attacking Fullback"
}



# -------------------------
# Feature groups
# -------------------------

FEATURE_GROUPS = {

    "Discipline & Progression": [
        "CrdY",
        "CrdR",
        "PrgC",
        "PrgP",
        "PrgR",
        "PrgDist%"
    ],

    "Shooting": [
        "Sh/90",
        "G/Sh",
        "Dist",
        "npxG/Sh",
        "np:G-xG"
    ],

    "Passing": [
        "Cmp%",
        "CrsPA",
        "xA/90",
        "xA per PPA",
        "TB",
        "Sw"
    ],

    "Creation": [
        "SCA90",
        "GCA90",
        "GCA per SCA",
        "TO",
        "Fld"
    ],

    "Crossing": [
        "Crs/90",
        "CornerShare%",
        "Inswing%"
    ],

    "Defending": [
        "Def",
        "TklW",
        "Att 3rd",
        "Tkl%",
        "Lost",
        "Int",
        "Clr",
        "Err",
        "Def3rd%"
    ],

    "Possession": [
        "Succ%",
        "Tkld%",
        "Carries per Touch",
        "Rec per Touch",
        "Att Pen/90",
        "CPA per Box Touch",
        "Mis/90",
        "Dis Ratio"
    ]
}


ALL_FEATURES = [
    feature
    for group in FEATURE_GROUPS.values()
    for feature in group
]



# -------------------------
# Load models
# -------------------------

@st.cache_resource
def load_models():

    scaler = joblib.load(
        MODEL_DIR / "scaler.joblib"
    )

    pca = joblib.load(
        MODEL_DIR / "pca.joblib"
    )

    kmeans = joblib.load(
        MODEL_DIR / "kmeans.joblib"
    )

    gmm = joblib.load(
        MODEL_DIR / "gmm.joblib"
    )

    features = joblib.load(
        MODEL_DIR / "features.joblib"
    )

    return (
        scaler,
        pca,
        kmeans,
        gmm,
        features
    )



# -------------------------
# Random generator
# -------------------------

def random_value(feature):

    if "%" in feature:
        return round(
            np.random.uniform(0, 100),
            2
        )

    if "/90" in feature:
        return round(
            np.random.uniform(0, 6),
            2
        )

    if "Ratio" in feature:
        return round(
            np.random.uniform(0, 1),
            2
        )

    if feature in [
        "CrdY",
        "CrdR",
        "Err",
        "Lost",
        "Int",
        "Clr"
    ]:
        return int(
            np.random.randint(0, 50)
        )

    return round(
        np.random.uniform(0, 50),
        2
    )



def randomize_features():

    return {
        feature: random_value(feature)
        for feature in ALL_FEATURES
    }



# -------------------------
# Prediction
# -------------------------

def predict(X):

    scaler, pca, kmeans, gmm, trained_features = load_models()


    missing = (
        set(trained_features)
        -
        set(X.columns)
    )

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )


    # Same order as training
    X = X[trained_features]


    X_scaled = scaler.transform(
        X
    )


    X_pca = pca.transform(
        X_scaled
    )


    kmeans_cluster = int(
        kmeans.predict(X_pca)[0]
    )


    gmm_probabilities = (
        gmm.predict_proba(X_pca)[0]
    )


    gmm_cluster = int(
        np.argmax(gmm_probabilities)
    )


    return (
        kmeans_cluster,
        gmm_cluster,
        gmm_probabilities
    )



# -------------------------
# Streamlit setup
# -------------------------

st.set_page_config(
    page_title="ScoutLens",
    page_icon="⚽",
    layout="wide"
)


st.title("⚽ ScoutLens")
st.subheader(
    "Football Player Clustering Model Demo"
)


st.write(
    "Generate or manually input player attributes and see the KMeans and GMM predictions."
)



# -------------------------
# Initialize state
# -------------------------

if "feature_values" not in st.session_state:

    st.session_state.feature_values = {
        feature: 0.0
        for feature in ALL_FEATURES
    }



# -------------------------
# Randomize button
# -------------------------

if st.button("🎲 Randomize Player"):

    st.session_state.feature_values = (
        randomize_features()
    )

    # Reset widget values
    for feature in ALL_FEATURES:

        widget_key = f"input_{feature}"

        if widget_key in st.session_state:
            del st.session_state[widget_key]

    st.rerun()



# -------------------------
# Inputs
# -------------------------

input_values = {}


for group, features in FEATURE_GROUPS.items():

    with st.expander(
        group,
        expanded=True
    ):

        cols = st.columns(3)

        for i, feature in enumerate(features):

            with cols[i % 3]:

                input_values[feature] = st.number_input(

                    feature,

                    value=float(
                        st.session_state.feature_values.get(
                            feature,
                            0.0
                        )
                    ),

                    step=0.1,

                    key=f"input_{feature}"
                )



# -------------------------
# Prediction
# -------------------------

if st.button("🚀 Predict"):

    X = pd.DataFrame(
        [input_values]
    )


    try:

        (
            kmeans_cluster,
            gmm_cluster,
            probabilities
        ) = predict(X)


    except Exception as e:

        st.error(
            str(e)
        )

        st.stop()



    st.divider()


    col1, col2 = st.columns(2)


    with col1:

        st.header("KMeans")

        st.metric(
            "Cluster",
            kmeans_cluster
        )

        st.success(
            KMEANS_LABELS.get(
                kmeans_cluster,
                "Unknown"
            )
        )


    with col2:

        st.header("GMM")

        st.metric(
            "Most likely Cluster",
            gmm_cluster
        )

        st.success(
            GMM_LABELS.get(
                gmm_cluster,
                "Unknown"
            )
        )



    st.divider()


    st.subheader(
        "GMM Cluster Probability"
    )


    probability_df = pd.DataFrame(
        {
            "Cluster": [
                GMM_LABELS.get(
                    i,
                    f"Cluster {i}"
                )
                for i in range(
                    len(probabilities)
                )
            ],

            "Probability (%)": (
                probabilities * 100
            ).round(2)
        }
    )


    st.dataframe(
        probability_df,
        use_container_width=True
    )