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


def test_conditional_cr_tightens_and_catches_violation() -> None:
    from change_audit.conditional import merge_conditional_rules, mine_conditional_rules

    n_short = 60
    n_long = 40
    # Short-gap transitions keep delta_s1 tightly in [0.9, 1.1] when delta_s0 ~ 1.0.
    # Long-gap transitions spread delta_s1 widely across [-5, 5], forcing wide base rules.
    rng = np.random.default_rng(11)
    d0 = np.concatenate([np.full(n_short, 1.0), np.full(n_long, 1.0)])
    d1 = np.concatenate(
        [
            rng.uniform(0.9, 1.1, size=n_short),
            rng.uniform(-5.0, 5.0, size=n_long),
        ]
    )
    gaps = np.concatenate([np.full(n_short, 1.0), np.full(n_long, 12.0)])
    train_deltas = pd.DataFrame(
        {
            "prev_record_id": np.arange(1, n_short + n_long + 1),
            "curr_record_id": np.arange(2, n_short + n_long + 2),
            "prev_ts": pd.date_range("2026-01-01", periods=n_short + n_long, freq="1h"),
            "curr_ts": pd.date_range("2026-01-01 01:00:00", periods=n_short + n_long, freq="1h"),
            "gap_hours": gaps,
            "delta_s0": d0,
            "delta_s1": d1,
        }
    )
    # Give s0 tiny variance so CR-Miner builds an interval for delta_s0.
    train_deltas["delta_s0"] = 1.0 + rng.uniform(-0.02, 0.02, size=n_short + n_long)

    base = mine_change_rules(train_deltas, ["s0", "s1"], theta=0.3, chi=0.7)
    cond = mine_conditional_rules(
        train_deltas, ["s0", "s1"], base.rules, theta=0.3, chi=0.7, tightness_margin=0.05
    )
    short_rules = [r for r in cond.kept_rules if r.condition == "gap_hours <= 6" and r.rhs_attr == "s1"]  # noqa: E501
    assert len(short_rules) >= 1
    assert cond.tightened_count >= 1 or cond.new_pair_count >= 1

    # A short-gap transition with delta_s1 = 3.0 violates the tight short-gap conditional rule.
    test_deltas = pd.DataFrame(
        {
            "prev_record_id": [200],
            "curr_record_id": [201],
            "prev_ts": [pd.Timestamp("2026-02-01 00:00:00")],
            "curr_ts": [pd.Timestamp("2026-02-01 01:00:00")],
            "gap_hours": [1.0],
            "delta_s0": [1.0],
            "delta_s1": [3.0],
        }
    )
    merged = merge_conditional_rules(base.rules, cond.kept_rules)
    res_cond = check_transitions(test_deltas, merged, threshold=0.5)
    assert res_cond[0].n_violated >= 1
    assert any(v.check_fired == "conditional_cr" and v.rhs_attr == "s1" for v in res_cond[0].violations)  # noqa: E501


def test_multi_antecedent_cr_discovers_and_checks_joint_rule() -> None:
    from change_audit.multi_antecedent import mine_multi_antecedent_rules

    rng = np.random.default_rng(19)
    n = 160
    # Rows 0..49:   s0~+1, s1~-1 (s2 noisy across [-3, 7])  -> s0's first tau=48 run is noisy
    # Rows 50..99:  s0~-1, s1~+1 (s2 noisy across [-3, 7])  -> s1's first tau=48 run is noisy
    # Rows 100..159: s0~+1, s1~+1 (s2 tight in [2.0, 2.2])  -> joint intersection hits 60/160=0.375
    # With theta=0.3 (tau=48), neither single antecedent yields the tight s2 rule,
    # whereas (s0~+1, s1~+1) skips rows 0..99 and finds the tight clean segment 100..159!
    d0 = np.concatenate(
        [
            1.0 + rng.uniform(-0.02, 0.02, 50),
            -1.0 + rng.uniform(-0.02, 0.02, 50),
            1.0 + rng.uniform(-0.02, 0.02, 60),
        ]
    )
    d1 = np.concatenate(
        [
            -1.0 + rng.uniform(-0.02, 0.02, 50),
            1.0 + rng.uniform(-0.02, 0.02, 50),
            1.0 + rng.uniform(-0.02, 0.02, 60),
        ]
    )
    d2 = np.concatenate(
        [
            rng.uniform(-3.0, 7.0, 50),
            rng.uniform(-3.0, 7.0, 50),
            2.1 + rng.uniform(-0.05, 0.05, 60),
        ]
    )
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
    base = mine_change_rules(train_deltas, ["s0", "s1", "s2"], theta=0.3, chi=0.7)
    multi = mine_multi_antecedent_rules(
        train_deltas, ["s0", "s1", "s2"], base, theta=0.3, chi=0.7, tightness_margin=0.02
    )
    joint = [r for r in multi.added_rules if r.lhs_attrs == ("s0", "s1") and r.rhs_attr == "s2"]
    assert len(joint) >= 1

    test_deltas = pd.DataFrame(
        {
            "prev_record_id": [300],
            "curr_record_id": [301],
            "prev_ts": [pd.Timestamp("2026-02-01 00:00:00")],
            "curr_ts": [pd.Timestamp("2026-02-01 01:00:00")],
            "gap_hours": [1.0],
            "delta_s0": [1.0],
            "delta_s1": [1.0],
            "delta_s2": [-2.7],
        }
    )
    res = check_transitions(test_deltas, joint, threshold=0.5)
    assert res[0].flagged
    assert any(v.check_fired == "multi_antecedent_cr" for v in res[0].violations)
