"""Raw dataset ingestion."""

from pathlib import Path

import pandas as pd


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a non-empty CSV file and raise a helpful error when unavailable."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    if not source.is_file():
        raise ValueError(f"Dataset path is not a file: {source}")

    dataframe = pd.read_csv(source)
    if dataframe.empty:
        raise ValueError(f"Dataset is empty: {source}")
    return dataframe
