#!/usr/bin/env python3
"""CLI to generate a submission.csv for home price prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from home_pred.io import load_csv_data, save_dataframe_csv
from home_pred.eda import explore_dataframe
from home_pred.preprocess import (
    drop_constant_and_high_missing,
    impute_missing_values,
    drop_high_cardinality_columns,
    one_hot_encode_and_align,
)
from home_pred.models import train_lgbm_cv


def create_features(df: pd.DataFrame, base_year: int | None = None, is_train: bool = True) -> pd.DataFrame:
    if base_year is None and "sale_year" in df.columns:
        base_year = int(df["sale_year"].max())
    if base_year is None:
        return df
    df = df.copy()
    if "sale_year" in df.columns:
        df["property_age"] = base_year - df["sale_year"]
    if {"latitude", "longitude"}.issubset(df.columns):
        df["geo_cluster"] = (df["latitude"] * 100).round().astype(int).astype(str) + "_" + (
            (df["longitude"] * 100).round().astype(int).astype(str)
        )
    if "sale_month" in df.columns:
        df["winter_sale"] = df["sale_month"].isin([11, 12, 1, 2]).astype(int)
    if {"bedrooms", "floorAreaSqM"}.issubset(df.columns):
        df["room_density"] = df["bedrooms"] / (df["floorAreaSqM"] + 1e-3)
    if {"bathrooms", "bedrooms"}.issubset(df.columns):
        df["bath_bed_ratio"] = df["bathrooms"] / (df["bedrooms"] + 1)
    if is_train and "price" in df.columns and "floorAreaSqM" in df.columns:
        df["price_per_sqm"] = df["price"] / (df["floorAreaSqM"] + 1e-3)
    else:
        df["price_per_sqm"] = np.nan
    return df


def add_missing_flags(df: pd.DataFrame, ref_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in ref_cols:
        if col in df.columns and df[col].isnull().any():
            df[f"{col}_missing"] = df[col].isnull().astype(int)
    return df


def cap_outliers(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = train_df.copy()
    test_df = test_df.copy()
    for col in cols:
        if col in train_df.columns:
            lower = train_df[col].quantile(0.01)
            upper = train_df[col].quantile(0.99)
            train_df[col] = train_df[col].clip(lower, upper)
        if col in test_df.columns and col in train_df.columns:
            lower = train_df[col].quantile(0.01)
            upper = train_df[col].quantile(0.99)
            test_df[col] = test_df[col].clip(lower, upper)
    return train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate submission.csv using LightGBM CV")
    parser.add_argument("--train", default="train.csv", help="Path to train.csv")
    parser.add_argument("--test", default="test.csv", help="Path to test.csv")
    parser.add_argument("--out", default="submission.csv", help="Output submission path")
    args = parser.parse_args()

    train = load_csv_data(args.train)
    test = load_csv_data(args.test)

    # Keep test IDs
    if "ID" not in test.columns:
        raise ValueError("Test set must have 'ID' column for submission.")
    test_ids = test["ID"].copy()

    # Feature engineering
    base_year = int(train["sale_year"].max()) if "sale_year" in train.columns else None
    train = create_features(train, base_year=base_year, is_train=True)
    test = create_features(test, base_year=base_year, is_train=False)

    # Missingness flags across union of columns
    all_cols = list(set(train.columns) | set(test.columns))
    train = add_missing_flags(train, all_cols)
    test = add_missing_flags(test, all_cols)

    # Drop irrelevant/high-missing
    train, test = drop_constant_and_high_missing(train, test, constant_cols=["country", "fullAddress", "postcode"], missing_threshold_fraction=0.2)

    # Outlier capping
    train, test = cap_outliers(
        train,
        test,
        cols=["price", "floorAreaSqM", "bedrooms", "bathrooms", "livingRooms"],
    )

    # Separate target
    if "price" not in train.columns:
        raise ValueError("Training data must contain 'price' column.")
    y_log = np.log1p(train["price"]).values

    # Encode and align
    X_train_df = train.drop(columns=["price"]) if "price" in train.columns else train.copy()
    X_test_df = test.copy()
    X_train_enc, X_test_enc = one_hot_encode_and_align(X_train_df, X_test_df)

    # Scale robustly
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    # Train LGBM with CV and predict
    cv_result = train_lgbm_cv(X_train_scaled, y_log, X_test_scaled)

    submission = pd.DataFrame({"ID": test_ids, "price": cv_result.predictions})
    save_dataframe_csv(submission, args.out, index=False)
    print("Saved submission to", args.out)


if __name__ == "__main__":
    main()


