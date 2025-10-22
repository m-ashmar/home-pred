from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

try:
    import lightgbm as lgb
    _lgb_available = True
except Exception:
    lgb = None  # type: ignore
    _lgb_available = False


@dataclass
class CVResult:
    fold_rmse: List[float]
    predictions: np.ndarray


def train_lgbm_cv(
    X_train: np.ndarray,
    y_train_log: np.ndarray,
    X_test: np.ndarray,
    n_splits: int = 7,
    random_state: int = 42,
    params: Dict | None = None,
) -> CVResult:
    if not _lgb_available:
        raise ImportError("LightGBM is required for this training function.")

    default_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "max_depth": -1,
        "min_child_samples": 20,
        "reg_alpha": 0.2,
        "reg_lambda": 0.4,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.9,
        "bagging_freq": 5,
        "verbose": -1,
        "n_jobs": -1,
    }
    model_params = {**default_params, **(params or {})}

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_rmses: List[float] = []
    test_preds_folds: List[np.ndarray] = []

    for train_idx, val_idx in kf.split(X_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train_log[train_idx], y_train_log[val_idx]

        model = lgb.LGBMRegressor(**model_params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        val_pred = model.predict(X_val)
        rmse = mean_squared_error(np.expm1(y_val), np.expm1(val_pred), squared=False)
        fold_rmses.append(rmse)

        test_pred_fold = np.expm1(model.predict(X_test))
        test_preds_folds.append(test_pred_fold)

    predictions = np.median(np.vstack(test_preds_folds), axis=0)
    return CVResult(fold_rmse=fold_rmses, predictions=predictions)


