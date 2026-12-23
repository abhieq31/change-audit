"""Deterministic process-anomaly injector for SECOM test-split evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def inject_process_anomalies(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sensor_cols: list[str],
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject spike, stuck_sensor, scale_slip, and slow_drift anomalies into ``test_df``.

    Uses only ``train_df`` delta standard deviations for scaling (no test leakage) and
    places all injections in disjoint row windows so transition labels never collide.
    Returns ``(corrupted_test_df, truth_df)``.
    """
    rng = np.random.default_rng(seed)
    corrupted = test_df.reset_index(drop=True).copy()
    n = len(corrupted)

    train_delta_std: dict[str, float] = {}
    for col in sensor_cols:
        std = float(train_df[col].diff().std(skipna=True))
        train_delta_std[col] = std if np.isfinite(std) and std > 0.0 else 1.0

    # Reserve non-overlapping windows with padding of 2 rows on each side.
    occupied = np.zeros(n, dtype=bool)
    occupied[:2] = True
    occupied[-2:] = True

    truth_rows: list[dict[str, object]] = []
    record_ids = corrupted["record_id"].to_numpy(dtype=int)

    def _find_window(length: int, sensor: str, require_nonzero: bool = False) -> int | None:
        starts = np.arange(2, n - length - 2)
        rng.shuffle(starts)
        vals = corrupted[sensor].to_numpy(dtype=float)
        for s in starts:
            lo = max(0, int(s) - 2)
            hi = min(n, int(s) + length + 2)
            if occupied[lo:hi].any():
                continue
            seg = vals[int(s) - 1 : int(s) + length + 1]
            if not np.all(np.isfinite(seg)):
                continue
            if require_nonzero and np.any(np.abs(vals[int(s) : int(s) + length]) < 1e-3):
                continue
            occupied[lo:hi] = True
            return int(s)
        return None

    def _record_transition(t_idx: int, sensor: str, inj_type: str) -> None:
        truth_rows.append(
            {
                "transition_idx": int(t_idx),
                "prev_record_id": int(record_ids[t_idx]),
                "curr_record_id": int(record_ids[t_idx + 1]),
                "sensor": sensor,
                "injection_type": inj_type,
                "is_anomaly": 1,
            }
        )

    # 1. Spike: 15 single-row impulses of +-6.0 * train_delta_std.
    for _ in range(15):
        col = sensor_cols[int(rng.integers(0, len(sensor_cols)))]
        start = _find_window(1, col)
        if start is None:
            raise RuntimeError("Could not place spike window")
        sign = float(rng.choice([-1.0, 1.0]))
        corrupted.loc[start, col] = float(corrupted.loc[start, col]) + sign * 6.0 * (
            train_delta_std[col]
        )
        _record_transition(start - 1, col, "spike")
        _record_transition(start, col, "spike")

    # 2. Stuck sensor: 4 segments x 9 identical rows (8 zero-delta transitions each = 32).
    for _ in range(4):
        col = sensor_cols[int(rng.integers(0, len(sensor_cols)))]
        start = _find_window(9, col)
        if start is None:
            raise RuntimeError("Could not place stuck_sensor window")
        stuck_val = float(corrupted.loc[start, col])
        corrupted.loc[start : start + 8, col] = stuck_val
        for t in range(start, start + 8):
            _record_transition(t, col, "stuck_sensor")

    # 3. Scale slip: 4 segments x 5 rows (2 x10, 2 /10); label boundary + internal transitions.
    for idx in range(4):
        factor = 10.0 if idx < 2 else 0.1
        # Try sensors until finding one with non-zero segment values.
        order_cols = list(sensor_cols)
        rng.shuffle(order_cols)
        placed = False
        for col in order_cols:
            start = _find_window(5, col, require_nonzero=True)
            if start is not None:
                corrupted.loc[start : start + 4, col] = (
                    corrupted.loc[start : start + 4, col].astype(float) * factor
                )
                for t in range(start - 1, start + 5):
                    _record_transition(t, col, "scale_slip")
                placed = True
                break
        if not placed:
            raise RuntimeError("Could not place scale_slip window")

    # 4. Slow drift: 3 segments x 15 rows adding +k * 0.4 * train_delta_std for k=1..15.
    for _ in range(3):
        col = sensor_cols[int(rng.integers(0, len(sensor_cols)))]
        start = _find_window(15, col)
        if start is None:
            raise RuntimeError("Could not place slow_drift window")
        step = 0.4 * train_delta_std[col]
        for k in range(15):
            row_idx = start + k
            corrupted.loc[row_idx, col] = float(corrupted.loc[row_idx, col]) + (k + 1) * step
            _record_transition(row_idx - 1, col, "slow_drift")

    truth_df = pd.DataFrame(truth_rows).sort_values("transition_idx").reset_index(drop=True)
    return corrupted, truth_df
