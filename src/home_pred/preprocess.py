from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def drop_constant_and_high_missing(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    constant_cols: List[str] | None = None,
    missing_threshold_fraction: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Drop constant columns and columns with too many missing values.

    Returns cleaned dataframes with aligned dropped columns.
    """
    constant_cols = constant_cols or []
    for col in constant_cols:
        if col in train_df.columns:
            train_df = train_df.drop(columns=[col])
        if col in test_df.columns:
            test_df = test_df.drop(columns=[col])

    threshold = missing_threshold_fraction * len(train_df)
    cols_to_drop = [col for col in train_df.columns if train_df[col].isnull().sum() > threshold]
    train_df = train_df.drop(columns=cols_to_drop)
    test_df = test_df.drop(columns=[col for col in cols_to_drop if col in test_df.columns])
    return train_df, test_df


def impute_missing_values(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Impute numeric with median and categorical with mode consistently across train/test."""
    # Numeric
    numeric_cols = train_df.select_dtypes(include=["float64", "int64"]).columns
    for col in numeric_cols:
        if train_df[col].isnull().any():
            median_value = train_df[col].median()
            train_df[col] = train_df[col].fillna(median_value)
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(median_value)

    # Categorical
    categorical_cols = train_df.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        if train_df[col].isnull().any():
            mode_value = train_df[col].mode()[0]
            train_df[col] = train_df[col].fillna(mode_value)
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(mode_value)

    return train_df, test_df


def drop_high_cardinality_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    columns: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    for col in columns:
        if col in train_df.columns:
            train_df = train_df.drop(columns=[col])
        if col in test_df.columns:
            test_df = test_df.drop(columns=[col])
    return train_df, test_df


def one_hot_encode_and_align(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One-hot encode categoricals and align train/test columns."""
    train_encoded = pd.get_dummies(train_df, drop_first=True)
    test_encoded = pd.get_dummies(test_df, drop_first=True)
    train_aligned, test_aligned = train_encoded.align(test_encoded, join="left", axis=1, fill_value=0)
    return train_aligned, test_aligned


