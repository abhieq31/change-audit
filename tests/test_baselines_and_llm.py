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


def test_llm_note_off_by_default_makes_zero_http_calls(monkeypatch) -> None:
    from change_audit.check import Violation
    from change_audit.llm_note import attach_llm_notes
    from change_audit.mine import ChangeRule

    called = False

    def _fail_urlopen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("urlopen must not be called when disabled")

    monkeypatch.setattr("urllib.request.urlopen", _fail_urlopen)

    rule_txt = ChangeRule(
        "R1", ("s0",), ((0.0, 1.0),), "s1", (0.0, 1.0), 0.8, 0.9, 0.2
    ).format_rule()
    v = Violation(
        transition_idx=0,
        prev_record_id=1,
        record_id=2,
        ts="2026-01-01 01:00:00",
        gap_hours=1.0,
        check_fired="cr",
        rule_id="R1",
        rule=rule_txt,
        lhs_attrs=("s0",),
        observed_lhs_deltas={"s0": 0.5},
        rhs_attr="s1",
        observed_rhs_delta=5.0,
        expected_rhs_intervals=[(0.0, 1.0)],
    )
    count = attach_llm_notes([v], enabled=False)
    assert count == 0
    assert not called
    assert v.llm_note is None


def test_llm_note_enabled_formats_one_line_with_mocked_urlopen(monkeypatch) -> None:
    import io
    import json

    from change_audit.audit_checks import AuditFinding
    from change_audit.llm_note import attach_llm_notes

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

    def _fake_urlopen(req, timeout=15.0):
        body = json.loads(req.data.decode("utf-8"))
        assert "empty_reason" in body["messages"][0]["content"]
        return _FakeResp(
            {"choices": [{"message": {"content": "Event 5 changed s0\nwith no reason."}}]}
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    finding = AuditFinding(
        event_ids=[5],
        record_id=1001,
        column="s0",
        changed_by="op_bob",
        check_fired="empty_reason",
        rule="reason.strip() != ''",
        observed="''",
        expected="non-empty justification",
    )
    count = attach_llm_notes([finding], enabled=True, api_key="test-key")
    assert count == 1
    assert finding.llm_note == "Event 5 changed s0 with no reason."

