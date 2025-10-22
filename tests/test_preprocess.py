import numpy as np
import pandas as pd

from home_pred.preprocess import (
    drop_constant_and_high_missing,
    impute_missing_values,
    drop_high_cardinality_columns,
    one_hot_encode_and_align,
)


def test_drop_constant_and_high_missing():
    train = pd.DataFrame({
        "A": [1, np.nan, 3, 4, 5],
        "country": ["UK"] * 5,
        "B": [np.nan, np.nan, np.nan, 4, 5],  # 60% missing
    })
    test = train.copy()
    cleaned_train, cleaned_test = drop_constant_and_high_missing(train, test, constant_cols=["country"], missing_threshold_fraction=0.2)
    assert "country" not in cleaned_train.columns
    assert "B" not in cleaned_train.columns
    assert set(cleaned_train.columns) == set(cleaned_test.columns)


def test_impute_missing_values_numeric_and_categorical():
    train = pd.DataFrame({
        "num": [1.0, np.nan, 3.0],
        "cat": ["x", None, "x"],
    })
    test = pd.DataFrame({
        "num": [np.nan, 2.0],
        "cat": [None, "x"],
    })
    imputed_train, imputed_test = impute_missing_values(train, test)
    assert imputed_train.isnull().sum().sum() == 0
    assert imputed_test.isnull().sum().sum() == 0


def test_one_hot_encode_and_align():
    train = pd.DataFrame({"num": [1, 2], "cat": ["x", "y"]})
    test = pd.DataFrame({"num": [3], "cat": ["y"]})
    enc_train, enc_test = one_hot_encode_and_align(train, test)
    assert set(enc_train.columns) == set(enc_test.columns)


