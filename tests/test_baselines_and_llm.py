"""Tests for MAD robust z-score and IsolationForest baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from change_audit.baselines import IsolationForestBaseline, MadZScoreBaseline


def _make_deltas(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "delta_s0": rng.normal(0.0, 1.0, size=n),
            "delta_s1": rng.normal(0.0, 2.0, size=n),
        }
    )


def test_mad_zscore_baseline_flags_spike_and_handles_nans() -> None:
    train = _make_deltas(120, seed=1)
    model = MadZScoreBaseline(["s0", "s1"], quantile=0.95).fit(train)
    train_scores, _ = model.score(train)
    assert np.isclose(model.threshold, np.quantile(train_scores, 0.95))

    test = pd.DataFrame(
        {
            "delta_s0": [0.1, np.nan, 15.0],
            "delta_s1": [0.2, np.nan, 0.0],
        }
    )
    flagged, scores, worst = model.predict(test)
    assert not flagged[0]
    assert not flagged[1]
    assert scores[1] == 0.0
    assert worst[1] == ""
    assert flagged[2]
    assert worst[2] == "s0"


def test_isolation_forest_baseline_flags_spike_and_handles_nans() -> None:
    train = _make_deltas(120, seed=2)
    model = IsolationForestBaseline(["s0", "s1"], n_estimators=100, quantile=0.95).fit(train)
    train_scores = model.score(train)
    assert np.isclose(model.threshold, np.quantile(train_scores, 0.95))

    test = pd.DataFrame(
        {
            "delta_s0": [0.0, np.nan, 20.0],
            "delta_s1": [0.0, 0.1, -25.0],
        }
    )
    flagged, scores = model.predict(test)
    assert not flagged[0]
    assert not flagged[1]
    assert np.isfinite(scores[1])
    assert flagged[2]
