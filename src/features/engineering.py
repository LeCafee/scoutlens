"""Feature selection and engineering for outfield-player playstyle modelling."""

from __future__ import annotations

import numpy as np
import pandas as pd


standard_summary_cols = ["90s", "Gls", "Ast", "PK", "CrdY", "CrdR", "PrgC", "PrgP", "PrgR"]
shooting_cols = ["Sh/90", "G/Sh", "Dist", "FK", "npxG/Sh", "np:G-xG"]
passing_cols = ["Cmp", "Cmp%", "PrgDist", "TotDist", "xA", "PPA", "CrsPA"]
pass_types_cols = ["Live", "Dead", "TB", "Sw", "Crs", "TI", "CK", "In"]
creation_actions_cols = ["SCA90", "GCA90", "PassDead", "TO", "Fld", "Def"]
defensive_cols = ["TklW", "Def 3rd", "Mid 3rd", "Att 3rd", "Tkl%", "Lost", "Int", "Clr", "Err"]
possession_cols = ["Touches", "Carries", "Rec", "Att Pen", "CPA", "Succ%", "Tkld%", "Mis", "Dis"]

ALL_FEATURES = (
    standard_summary_cols
    + shooting_cols
    + passing_cols
    + pass_types_cols
    + creation_actions_cols
    + defensive_cols
    + possession_cols
)

columns_to_drop = [
    "90s",
    # Redundant raw components replaced by engineered ratios.
    "PrgDist", "TotDist", "PPA", "CK", "In", "Def 3rd", "Mid 3rd",
    # Raw counts replaced by per-90 or ratio features.
    "Crs", "Touches", "Carries", "Rec", "Att Pen", "CPA", "Mis", "Dis",
    # Tactical assignment and team-volume features intentionally excluded.
    "Gls", "Ast", "PK", "TI", "Live", "Dead", "PassDead",
    "xA", "Cmp", "FK",
]


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two numeric series; undefined ratios are represented as zero."""
    numerator = pd.to_numeric(numerator, errors="coerce").astype(float)
    denominator = pd.to_numeric(denominator, errors="coerce").astype(float)
    values = np.divide(
        numerator.to_numpy(),
        denominator.to_numpy(),
        out=np.zeros(len(numerator), dtype=float),
        where=denominator.to_numpy() != 0,
    )
    values[~np.isfinite(values)] = 0.0
    return pd.Series(values, index=numerator.index)


def filter_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select the raw columns used to build the 42 modelling features."""
    missing = sorted(set(ALL_FEATURES).difference(df.columns))
    if missing:
        raise ValueError(f"Raw dataset is missing required feature columns: {missing}")
    return df.loc[:, ALL_FEATURES].copy()


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create per-90, progression, creation, defensive, and possession ratios."""
    required = {
        "PrgDist", "TotDist", "Crs", "90s", "CK", "In", "xA", "PPA",
        "GCA90", "SCA90", "Def 3rd", "Mid 3rd", "Att 3rd", "Carries",
        "Touches", "Rec", "Att Pen", "CPA", "Mis", "Dis",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {missing}")

    result = df.copy()
    result["PrgDist%"] = _safe_ratio(result["PrgDist"], result["TotDist"])
    result["Crs/90"] = _safe_ratio(result["Crs"], result["90s"])
    result["Corner-to-Cross Ratio"] = _safe_ratio(result["CK"], result["Crs"])
    result["Inswing%"] = _safe_ratio(result["In"], result["CK"])
    result["xA/90"] = _safe_ratio(result["xA"], result["90s"])
    result["xA per PPA"] = _safe_ratio(result["xA"], result["PPA"])
    result["GCA per SCA"] = _safe_ratio(result["GCA90"], result["SCA90"])

    total_defensive_actions = (
        result["Def 3rd"] + result["Mid 3rd"] + result["Att 3rd"]
    )
    result["Def3rd%"] = _safe_ratio(result["Def 3rd"], total_defensive_actions)

    result["Carries per Touch"] = _safe_ratio(result["Carries"], result["Touches"])
    result["Rec per Touch"] = _safe_ratio(result["Rec"], result["Touches"])
    result["Att Pen/90"] = _safe_ratio(result["Att Pen"], result["90s"])
    result["CPA per Box Touch"] = _safe_ratio(result["CPA"], result["Att Pen"])
    result["Mis/90"] = _safe_ratio(result["Mis"], result["90s"])
    result["Dis Ratio"] = _safe_ratio(result["Dis"], result["Mis"] + result["Dis"])

    return result


def drop_features(df: pd.DataFrame) -> pd.DataFrame:
    """Remove source columns replaced by engineered features or excluded by design."""
    return df.drop(columns=columns_to_drop, errors="ignore").copy()
