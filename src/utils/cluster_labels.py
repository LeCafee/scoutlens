"""Human-readable descriptions for the five data-derived KMeans clusters."""

CLUSTER_LABELS = {
    0: "Ball-Winning Progressor",
    1: "Defensive Stopper",
    2: "Penalty-Box Forward",
    3: "Creative Ball-Carrier",
    4: "Attacking Fullback",
}

CLUSTER_DESCRIPTIONS = {
    0: "Combines defensive work with progressive distribution from deeper areas.",
    1: "Prioritizes defensive actions, clearances, interceptions, and reliable progression.",
    2: "Shows a finishing-oriented profile with frequent shots and penalty-area involvement.",
    3: "Advances attacks through progressive carries, receptions, and chance creation.",
    4: "Contributes from wide areas through crossing, progression, and supporting defensive work.",
}

CLUSTER_PROFILE_FEATURES = [
    "TklW", "Int", "PrgP", "PrgC", "PrgR", "xA/90", "SCA90", "Sh/90",
    "npxG/Sh", "Crs/90",
]
