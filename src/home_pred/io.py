from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd


PathLike = Union[str, Path]


def load_csv_data(file_path: PathLike) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame.

    The function accepts either a string path or a pathlib.Path.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    return pd.read_csv(path)


def save_dataframe_csv(df: pd.DataFrame, file_path: PathLike, index: bool = False) -> None:
    """Save a pandas DataFrame to CSV, creating parent directories if needed."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


