"""SECOM loading, data-quality profiling, and train-only sensor selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def sensor_columns(df: pd.DataFrame) -> list[str]:
    """Return sensor column names sorted by numeric suffix (s0, s1, ...)."""
    cols = [c for c in df.columns if c.startswith("s") and c[1:].isdigit()]
    return sorted(cols, key=lambda c: int(c[1:]))


def load_secom(data_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Load SECOM measurements and labels, stably ordered by timestamp."""
    base = Path(data_dir)
    data_path = base / "secom.data"
    labels_path = base / "secom_labels.data"
    if not data_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"SECOM files not found in {base}. Run `python data/download_secom.py` first."
        )

    features = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN"])
    features.columns = [f"s{i}" for i in range(features.shape[1])]

    labels_raw = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=["pass_fail", "ts_str"],
        quotechar='"',
    )
    ts = pd.to_datetime(labels_raw["ts_str"], format="%d/%m/%Y %H:%M:%S")

    df = features.copy()
    df.insert(0, "pass_fail", labels_raw["pass_fail"].astype(int))
    df.insert(0, "ts", ts)
    df.insert(0, "record_id", np.arange(1, len(df) + 1, dtype=int))

    df = df.sort_values(by=["ts", "record_id"], kind="mergesort").reset_index(drop=True)
    return df


def summarize_secom(df: pd.DataFrame) -> dict[str, object]:
    """Compute a summary of SECOM dimensions, missingness, skew, constants, and gaps."""
    s_cols = sensor_columns(df)
    vals = df[s_cols]
    n_rows = int(len(df))
    n_sensors = int(len(s_cols))
    total_cells = n_rows * n_sensors
    missing_cells = int(vals.isna().sum().sum())
    miss_rates = vals.isna().mean()
    nunique = vals.nunique(dropna=True)
    skewness = vals.skew(skipna=True, numeric_only=True).abs()

    ts = pd.to_datetime(df["ts"]).sort_values(kind="mergesort")
    gaps_hours = ts.diff().dt.total_seconds().dropna() / 3600.0
    duplicate_timestamps = int((gaps_hours == 0.0).sum())

    return {
        "n_rows": n_rows,
        "n_sensors": n_sensors,
        "n_pass": int((df["pass_fail"] == -1).sum()),
        "n_fail": int((df["pass_fail"] == 1).sum()),
        "missing_cells": missing_cells,
        "missing_pct": float(100.0 * missing_cells / total_cells) if total_cells else 0.0,
        "cols_with_missing": int((miss_rates > 0).sum()),
        "cols_over_50pct_missing": int((miss_rates > 0.5).sum()),
        "constant_cols": int((nunique <= 1).sum()),
        "skewed_cols_abs_gt_2": int((skewness > 2.0).sum()),
        "duplicate_timestamps": duplicate_timestamps,
        "min_ts": str(ts.iloc[0]),
        "max_ts": str(ts.iloc[-1]),
        "gap_median_hours": float(gaps_hours.median()),
        "gap_p90_hours": float(gaps_hours.quantile(0.9)),
        "gap_max_hours": float(gaps_hours.max()),
        "pairs_gap_le_6h": int((gaps_hours <= 6.0).sum()),
        "pairs_gap_gt_6h": int((gaps_hours > 6.0).sum()),
    }


def select_active_sensors(
    train_df: pd.DataFrame,
    max_missing_rate: float = 0.05,
    min_unique: int = 50,
    max_cols: int = 25,
    max_abs_corr: float = 0.995,
) -> list[str]:
    """Select active, non-duplicate, strongly coupled sensors using ONLY ``train_df``.

    Ranking uses the mean of each sensor's top-3 absolute consecutive-delta correlations
    (excluding near-identical duplicates with ``|r| > max_abs_corr``), then returns the
    top ``max_cols`` sensors ordered by sensor index.
    """
    s_cols = sensor_columns(train_df)
    candidates: list[str] = []
    for col in s_cols:
        series = train_df[col]
        if float(series.isna().mean()) > max_missing_rate:
            continue
        if int(series.nunique(dropna=True)) < min_unique:
            continue
        if float(series.std(skipna=True)) == 0.0:
            continue
        candidates.append(col)

    if len(candidates) <= max_cols:
        return sorted(candidates, key=lambda c: int(c[1:]))

    ordered = train_df.sort_values(by=["ts", "record_id"], kind="mergesort")
    delta_df = ordered[candidates].diff().iloc[1:]
    corr = delta_df.corr(min_periods=max(50, int(0.5 * len(delta_df)))).abs().fillna(0.0)

    # Deduplicate near-identical sensors greedily, keeping the lower sensor index.
    kept: list[str] = []
    for col in sorted(candidates, key=lambda c: int(c[1:])):
        if any(float(corr.loc[col, prev]) > max_abs_corr for prev in kept):
            continue
        kept.append(col)

    if len(kept) <= max_cols:
        return kept

    sub_corr = corr.loc[kept, kept].to_numpy(copy=True)
    np.fill_diagonal(sub_corr, 0.0)
    top3_scores: list[tuple[float, int, str]] = []
    for i, col in enumerate(kept):
        row = np.sort(sub_corr[i])[::-1]
        score = float(row[:3].mean())
        top3_scores.append((score, -int(col[1:]), col))

    top3_scores.sort(reverse=True)
    selected = [col for _, _, col in top3_scores[:max_cols]]
    return sorted(selected, key=lambda c: int(c[1:]))
