"""Validation splits and evaluation metrics for Spotter Freight Rate Assessment."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error


RANDOM_SEED = 42


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics on posted_rate scale ($)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_t - y_p)
    mape = float(np.mean(abs_err / np.maximum(np.abs(y_t), 1e-6)) * 100.0)
    return {
        "rmse": round(float(root_mean_squared_error(y_t, y_p)), 3),
        "mae": round(float(mean_absolute_error(y_t, y_p)), 3),
        "medae": round(float(median_absolute_error(y_t, y_p)), 3),
        "r2": round(float(r2_score(y_t, y_p)), 5),
        "mape_pct": round(mape, 3),
        "p95_abs_err": round(float(np.percentile(abs_err, 95)), 3),
    }


def get_chrono_sep_oct_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Primary chronological split: Train Jan-Aug 2025, Validate Sep-Oct 2025."""
    dates = pd.to_datetime(df["date"])
    train_mask = dates < pd.Timestamp("2025-09-01")
    return df.loc[train_mask].copy(), df.loc[~train_mask].copy()


def get_chrono_oct_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recent temporal holdout: Train Jan-Sep 2025, Validate Oct 2025."""
    dates = pd.to_datetime(df["date"])
    train_mask = dates < pd.Timestamp("2025-10-01")
    return df.loc[train_mask].copy(), df.loc[~train_mask].copy()


def get_unseen_city_folds(
    df: pd.DataFrame, n_folds: int = 4, seed: int = RANDOM_SEED
) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield folds where held-out cities never appear as pickup or delivery in training."""
    cities = np.array(sorted(set(df["pickup"].unique()) | set(df["delivery"].unique())))
    rng = np.random.default_rng(seed)
    rng.shuffle(cities)
    city_groups = np.array_split(cities, n_folds)

    for fold_idx, held_out in enumerate(city_groups):
        held_set = set(held_out.tolist())
        val_mask = df["pickup"].isin(held_set) | df["delivery"].isin(held_set)
        yield f"city_fold_{fold_idx}", df.loc[~val_mask].copy(), df.loc[val_mask].copy()


def get_spatio_temporal_split(
    df: pd.DataFrame, n_heldout_cities: int = 8, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Combined split: Train Jan-Aug (excl. 8 cities), Val_seen & Val_unseen in Sep-Oct."""
    dates = pd.to_datetime(df["date"])
    cities = np.array(sorted(set(df["pickup"].unique()) | set(df["delivery"].unique())))
    rng = np.random.default_rng(seed)
    held_set = set(rng.choice(cities, size=n_heldout_cities, replace=False).tolist())

    is_sep_oct = dates >= pd.Timestamp("2025-09-01")
    involves_held = df["pickup"].isin(held_set) | df["delivery"].isin(held_set)

    train_df = df.loc[(~is_sep_oct) & (~involves_held)].copy()
    val_seen_df = df.loc[is_sep_oct & (~involves_held)].copy()
    val_unseen_df = df.loc[is_sep_oct & involves_held].copy()
    return train_df, val_seen_df, val_unseen_df
