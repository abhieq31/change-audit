"""Tests for CR mining, checking on hand-made fixture, and context beta down-weighting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from change_audit.check import check_transitions
from change_audit.context import ContextBetaModel
from change_audit.deltas import compute_deltas
from change_audit.mine import ChangeRule, mine_change_rules

FIXTURE = Path(__file__).parent / "fixtures" / "hand_made_10rows.csv"


def test_hand_made_10row_fixture_flags_only_violation() -> None:
    df = pd.read_csv(FIXTURE)
    train_df = df.iloc[:8].copy()
    test_df = df.iloc[7:].copy()  # includes rows 8->9 (clean) and 9->10 (violation)

    train_deltas = compute_deltas(train_df, ["s0", "s1"]).deltas
    mining = mine_change_rules(train_deltas, ["s0", "s1"], theta=0.4, chi=0.7)
    assert any(r.lhs_attrs == ("s0",) and r.rhs_attr == "s1" for r in mining.rules)

    test_deltas = compute_deltas(test_df, ["s0", "s1"]).deltas
    results = check_transitions(test_deltas, mining.rules, threshold=0.5)
    assert len(results) == 2

    # Transition 8 -> 9 is clean.
    assert results[0].curr_record_id == 9
    assert results[0].n_violated == 0
    assert not results[0].flagged

    # Transition 9 -> 10 has delta_s0 = +1.0, delta_s1 = -10.0 -> must be flagged with evidence.
    bad = results[1]
    assert bad.curr_record_id == 10
    assert bad.flagged
    assert bad.n_violated >= 1
    v = next(v for v in bad.violations if v.rhs_attr == "s1")
    assert v.check_fired == "cr"
    assert v.record_id == 10
    assert np.isclose(v.observed_rhs_delta, -10.0)
    assert v.expected_rhs_intervals[0][0] > 0.0


def test_context_beta_downweights_context_explained_change() -> None:
    rng = np.random.default_rng(7)
    n = 120
    # s0 is a strong context driver of s1; occasional joint jumps occur in training.
    d0 = rng.normal(0.0, 1.0, size=n)
    jump_idx = np.arange(10, n, 15)
    d0[jump_idx] += 5.0
    d1 = 0.9 * d0 + rng.normal(0.0, 0.2, size=n)
    d2 = rng.normal(0.0, 1.0, size=n)

    train_deltas = pd.DataFrame(
        {
            "prev_record_id": np.arange(1, n + 1),
            "curr_record_id": np.arange(2, n + 2),
            "prev_ts": pd.date_range("2026-01-01", periods=n, freq="1h"),
            "curr_ts": pd.date_range("2026-01-01 01:00:00", periods=n, freq="1h"),
            "gap_hours": np.ones(n),
            "delta_s0": d0,
            "delta_s1": d1,
            "delta_s2": d2,
        }
    )
    model = ContextBetaModel(["s0", "s1", "s2"], window_size=4).fit(train_deltas)

    # Row 0: both s0 and s1 jump together (context-explained).
    # Row 1: s1 jumps alone while s0 stays flat (unexplained).
    test_deltas = pd.DataFrame(
        {
            "prev_record_id": [121, 122],
            "curr_record_id": [122, 123],
            "prev_ts": pd.date_range("2026-01-10", periods=2, freq="1h"),
            "curr_ts": pd.date_range("2026-01-10 01:00:00", periods=2, freq="1h"),
            "gap_hours": [1.0, 1.0],
            "delta_s0": [5.0, 0.0],
            "delta_s1": [5.0, 5.0],
            "delta_s2": [0.0, 0.0],
        }
    )
    ctx_scores = model.score(test_deltas, history_deltas=train_deltas)
    # Context-explained jump should have lower weight than unexplained jump.
    assert ctx_scores.weights["s1"][0] < ctx_scores.weights["s1"][1]

    rule = ChangeRule(
        rule_id="R1",
        lhs_attrs=("s2",),
        lhs_intervals=((-10.0, 10.0),),
        rhs_attr="s1",
        rhs_interval=(-1.0, 1.0),
        support=0.8,
        confidence=0.9,
        tightness=0.2,
    )
    res_plain = check_transitions(test_deltas, [rule], threshold=0.1, use_beta=False)
    res_beta = check_transitions(
        test_deltas, [rule], threshold=0.1, context_scores=ctx_scores, use_beta=True
    )
    assert res_plain[0].score == res_plain[1].score == 1.0
    assert res_beta[0].score < res_beta[1].score
