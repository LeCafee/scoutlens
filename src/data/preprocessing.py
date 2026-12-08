"""Data-cleaning helpers for the ScoutLens training workflow."""

from __future__ import annotations

import numpy as np
import pandas as pd


def filter_players(df: pd.DataFrame, min_appearances: int = 20) -> pd.DataFrame:
    """Keep outfield players who made at least ``min_appearances`` appearances."""
    required = {"Pos", "MP"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns required for player filtering: {sorted(missing)}")

    positions = df["Pos"].fillna("").astype(str)
    is_goalkeeper = positions.apply(
        lambda value: "GK" in {part.strip() for part in value.split(",")}
    )
    appearances = pd.to_numeric(df["MP"], errors="coerce").fillna(0)

    return df.loc[~is_goalkeeper & (appearances >= min_appearances)].copy()


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Replace non-finite numeric values and missing cells with safe defaults.

    Numeric missing values are set to zero to preserve the original project's
    imputation strategy. Text metadata is set to an empty string.
    """
    result = df.copy()
    numeric_columns = result.select_dtypes(include=[np.number]).columns
    text_columns = result.columns.difference(numeric_columns)

    if len(numeric_columns):
        result[numeric_columns] = (
            result[numeric_columns]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )
    if len(text_columns):
        result[text_columns] = result[text_columns].fillna("")

    return result


def clean_data(df: pd.DataFrame, min_appearances: int = 20) -> pd.DataFrame:
    """Apply the project's outfield-player and appearance filters."""
    return handle_missing(filter_players(df, min_appearances=min_appearances))
