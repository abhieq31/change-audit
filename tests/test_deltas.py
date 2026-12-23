"""Tests for consecutive time-ordered deltas, gap handling, and missing-value policy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from change_audit.deltas import compute_deltas


def test_compute_deltas_sorts_by_timestamp_and_breaks_ties_stably() -> None:
    df = pd.DataFrame(
        {
            "record_id": [3, 1, 2, 4],
            "ts": [
                "2026-01-01 09:00:00",
                "2026-01-01 01:00:00",
                "2026-01-01 01:00:00",
                "2026-01-01 10:00:00",
            ],
            "pass_fail": [-1, -1, 1, -1],
            "s0": [30.0, 10.0, 12.0, 35.0],
        }
    )
    res = compute_deltas(df, ["s0"], gap_threshold_hours=6.0)
    assert res.total_pairs == 3
    assert res.deltas["prev_record_id"].tolist() == [1, 2, 3]
    assert res.deltas["curr_record_id"].tolist() == [2, 3, 4]
    assert res.deltas["delta_s0"].tolist() == [2.0, 18.0, 5.0]
    assert res.deltas["gap_hours"].tolist() == [0.0, 8.0, 1.0]
    assert res.deltas["is_long_gap"].tolist() == [False, True, False]
    assert res.long_gap_pairs == 1
    assert res.deltas["curr_pass_fail"].tolist() == [1, -1, -1]


def test_compute_deltas_skips_missing_pairs_without_interpolation() -> None:
    df = pd.DataFrame(
        {
            "record_id": [1, 2, 3, 4, 5],
            "ts": pd.date_range("2026-01-01", periods=5, freq="1h"),
            "s0": [1.0, np.nan, 5.0, 7.0, 10.0],
            "s1": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    res = compute_deltas(df, ["s0", "s1"])
    assert res.total_pairs == 4
    assert res.skipped_pairs_per_col == {"s0": 2, "s1": 0}
    assert res.any_missing_pairs == 2
    assert np.isnan(res.deltas.loc[0, "delta_s0"])
    assert np.isnan(res.deltas.loc[1, "delta_s0"])
    assert res.deltas.loc[2, "delta_s0"] == 2.0
    assert res.deltas.loc[3, "delta_s0"] == 3.0
    assert res.deltas["delta_s1"].tolist() == [10.0, 10.0, 10.0, 10.0]


def test_compute_deltas_rejects_unknown_missing_policy() -> None:
    df = pd.DataFrame(
        {
            "record_id": [1, 2],
            "ts": pd.date_range("2026-01-01", periods=2, freq="1h"),
            "s0": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="skip_pair"):
        compute_deltas(df, ["s0"], missing_policy="interpolate")
