"""Consecutive time-ordered deltas with explicit missing-value and gap handling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DeltaResult:
    """Computed consecutive deltas together with skip and gap statistics."""

    deltas: pd.DataFrame
    sensor_cols: list[str]
    total_pairs: int
    skipped_pairs_per_col: dict[str, int]
    any_missing_pairs: int
    missing_policy: str
    gap_threshold_hours: float | None
    long_gap_pairs: int


def compute_deltas(
    df: pd.DataFrame,
    sensor_cols: list[str],
    ts_col: str = "ts",
    id_col: str = "record_id",
    missing_policy: str = "skip_pair",
    gap_threshold_hours: float = 6.0,
) -> DeltaResult:
    """Compute consecutive deltas ``value_t - value_(t-1)`` ordered by timestamp.

    Missing values are never silently interpolated. Under ``missing_policy="skip_pair"``,
    any pair where either endpoint is missing or non-finite yields ``NaN`` for that column
    and is counted in ``skipped_pairs_per_col``.
    """
    if missing_policy != "skip_pair":
        raise ValueError(
            f"Unsupported missing_policy={missing_policy!r}; only 'skip_pair' is supported "
            "(no silent interpolation)."
        )

    sort_cols = [ts_col, id_col] if id_col in df.columns else [ts_col]
    ordered = df.copy()
    ordered[ts_col] = pd.to_datetime(ordered[ts_col])
    ordered = ordered.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)

    n_rows = len(ordered)
    if n_rows < 2:
        empty_cols = [
            "prev_record_id",
            "curr_record_id",
            "prev_ts",
            "curr_ts",
            "gap_hours",
            "is_long_gap",
            *[f"delta_{c}" for c in sensor_cols],
        ]
        if "pass_fail" in ordered.columns:
            empty_cols.append("curr_pass_fail")
        return DeltaResult(
            deltas=pd.DataFrame(columns=empty_cols),
            sensor_cols=list(sensor_cols),
            total_pairs=0,
            skipped_pairs_per_col={c: 0 for c in sensor_cols},
            any_missing_pairs=0,
            missing_policy=missing_policy,
            gap_threshold_hours=gap_threshold_hours,
            long_gap_pairs=0,
        )

    ts = ordered[ts_col]
    gap_hours = (ts.iloc[1:].to_numpy() - ts.iloc[:-1].to_numpy()) / np.timedelta64(1, "h")
    gap_hours = gap_hours.astype(float)
    is_long_gap = gap_hours > float(gap_threshold_hours)

    if id_col in ordered.columns:
        ids = ordered[id_col].to_numpy()
    else:
        ids = np.arange(1, n_rows + 1, dtype=int)

    data: dict[str, object] = {
        "prev_record_id": ids[:-1],
        "curr_record_id": ids[1:],
        "prev_ts": ts.iloc[:-1].to_numpy(),
        "curr_ts": ts.iloc[1:].to_numpy(),
        "gap_hours": gap_hours,
        "is_long_gap": is_long_gap,
    }
    if "pass_fail" in ordered.columns:
        data["curr_pass_fail"] = ordered["pass_fail"].iloc[1:].to_numpy(dtype=int)

    skipped_per_col: dict[str, int] = {}
    any_missing_mask = np.zeros(n_rows - 1, dtype=bool)
    for col in sensor_cols:
        arr = ordered[col].to_numpy(dtype=float)
        prev_vals = arr[:-1]
        curr_vals = arr[1:]
        valid = np.isfinite(prev_vals) & np.isfinite(curr_vals)
        delta_arr = np.full(n_rows - 1, np.nan, dtype=float)
        delta_arr[valid] = curr_vals[valid] - prev_vals[valid]
        data[f"delta_{col}"] = delta_arr
        skipped_per_col[col] = int((~valid).sum())
        any_missing_mask |= ~valid

    delta_df = pd.DataFrame(data)
    return DeltaResult(
        deltas=delta_df,
        sensor_cols=list(sensor_cols),
        total_pairs=n_rows - 1,
        skipped_pairs_per_col=skipped_per_col,
        any_missing_pairs=int(any_missing_mask.sum()),
        missing_policy=missing_policy,
        gap_threshold_hours=gap_threshold_hours,
        long_gap_pairs=int(is_long_gap.sum()),
    )
