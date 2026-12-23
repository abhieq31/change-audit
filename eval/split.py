"""Chronological train/test split for SECOM evaluation."""

from __future__ import annotations

import pandas as pd


def time_split(
    df: pd.DataFrame,
    train_frac: float = 0.6,
    ts_col: str = "ts",
    id_col: str = "record_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` chronologically into (train_df, test_df) without shuffling."""
    sort_cols = [ts_col, id_col] if id_col in df.columns else [ts_col]
    ordered = df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
    n_train = int(train_frac * len(ordered))
    return ordered.iloc[:n_train].copy(), ordered.iloc[n_train:].copy()
