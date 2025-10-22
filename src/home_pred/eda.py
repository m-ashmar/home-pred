from __future__ import annotations

import pandas as pd


def explore_dataframe(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """Print basic EDA info for a DataFrame.

    - Head (first 5 rows)
    - dtypes
    - missing counts
    """
    print(f"\n--- {name}: First 5 Rows ---")
    print(df.head())
    print(f"\n--- {name}: Data Types ---")
    print(df.dtypes)
    print(f"\n--- {name}: Missing Values ---")
    print(df.isnull().sum())


