"""Tests for append-only SQLite audit schema and deterministic simulator."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from audit.simulate import apply_audited_update, init_audit_db, simulate_audit_trail


def test_audit_log_is_append_only_and_triggers_capture_updates(tmp_path: Path) -> None:
    db = tmp_path / "test_audit.db"
    conn = init_audit_db(db, sensor_cols=["s0", "s1"])
    try:
        conn.execute(
            "INSERT INTO measurements (id, ts, pass_fail, s0, s1) VALUES (?, ?, ?, ?, ?)",
            (1, "2026-01-01 08:00:00", -1, 10.0, 20.0),
        )
        eid = apply_audited_update(
            conn,
            record_id=1,
            column="s0",
            new_value=11.5,
            changed_by="op_alice",
            event_time="2026-01-01 08:30:00",
            recorded_time="2026-01-01 09:00:00",
            reason="Typo fix",
        )
        conn.commit()

        row = conn.execute(
            'SELECT event_id, record_id, "column", old_value, new_value, '
            "changed_by, event_time, recorded_time, reason FROM audit_log"
        ).fetchone()
        assert row == (
            eid,
            1,
            "s0",
            10.0,
            11.5,
            "op_alice",
            "2026-01-01 08:30:00",
            "2026-01-01 09:00:00",
            "Typo fix",
        )

        # Updating a sensor to the exact same value should NOT log a redundant row.
        conn.execute("UPDATE measurements SET s0 = 11.5 WHERE id = 1")
        assert conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == 1

        # UPDATE and DELETE on audit_log must fail with IntegrityError.
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE audit_log SET reason = 'tampered' WHERE event_id = ?", (eid,))

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM audit_log WHERE event_id = ?", (eid,))
    finally:
        conn.close()


def test_simulator_is_deterministic(tmp_path: Path) -> None:
    db1 = tmp_path / "sim1.db"
    db2 = tmp_path / "sim2.db"
    gt1 = simulate_audit_trail(db_path=db1, seed=42)
    gt2 = simulate_audit_trail(db_path=db2, seed=42)
    assert gt1.equals(gt2)
    assert len(gt1) > 0

    c1 = sqlite3.connect(str(db1))
    c2 = sqlite3.connect(str(db2))
    try:
        rows1 = c1.execute("SELECT * FROM audit_log ORDER BY event_id").fetchall()
        rows2 = c2.execute("SELECT * FROM audit_log ORDER BY event_id").fetchall()
        assert rows1 == rows2
    finally:
        c1.close()
        c2.close()


def test_all_audit_checks_and_benign_negatives(tmp_path: Path) -> None:
    import pandas as pd

    from change_audit.audit_checks import fit_pass_ranges, run_audit_checks
    from change_audit.mine import ChangeRule

    db = tmp_path / "checks.db"
    conn = init_audit_db(db, sensor_cols=["s0", "s1"])
    try:
        rows = [
            (1, "2026-01-01 08:00:00", -1, 10.0, 20.0),
            (2, "2026-01-01 09:00:00", -1, 11.0, 20.1),
            (3, "2026-01-01 10:00:00", -1, 12.0, 20.2),
            (4, "2026-01-01 11:00:00", -1, 13.0, 20.3),
            (5, "2026-01-01 12:00:00", 1, 50.0, 20.4),   # fail unit, s0 far above pass range
            (6, "2026-01-01 13:00:00", -1, 14.0, 20.5),
            (7, "2026-01-01 14:00:00", -1, 99.0, 20.6),  # neighbor copy target (adj id=6 has 14.0)
            (8, "2026-01-01 15:00:00", -1, 15.0, 20.7),
        ]
        conn.executemany(
            "INSERT INTO measurements (id, ts, pass_fail, s0, s1) VALUES (?, ?, ?, ?, ?)",
            rows,
        )

        # Benign edit on id=1 (should NOT trigger any check).
        e_benign = apply_audited_update(
            conn, 1, "s0", 10.2, "op_alice",
            "2026-01-01 08:20:00", "2026-01-01 09:00:00", "Typo fix verified",
        )
        # (1) empty_reason on id=2
        e_empty = apply_audited_update(
            conn, 2, "s0", 11.1, "op_bob",
            "2026-01-01 09:10:00", "2026-01-01 09:30:00", "   ",
        )
        # (2) late_entry on id=3 (48h delay)
        e_late = apply_audited_update(
            conn, 3, "s0", 12.1, "op_bob",
            "2026-01-01 10:10:00", "2026-01-03 10:10:00", "Late sheet entry",
        )
        # (3) backdated_event on id=4 (event_time before measurement.ts)
        e_back = apply_audited_update(
            conn, 4, "s0", 13.1, "op_chen",
            "2026-01-01 08:00:00", "2026-01-01 12:00:00", "Retroactive note",
        )
        # (4) repeated_edits on id=6 (3 edits by op_diaz)
        e_rep1 = apply_audited_update(
            conn, 6, "s0", 14.1, "op_diaz",
            "2026-01-01 13:10:00", "2026-01-01 13:20:00", "Tune 1",
        )
        e_rep2 = apply_audited_update(
            conn, 6, "s0", 14.2, "op_diaz",
            "2026-01-01 13:30:00", "2026-01-01 13:40:00", "Tune 2",
        )
        e_rep3 = apply_audited_update(
            conn, 6, "s0", 14.3, "op_diaz",
            "2026-01-01 13:50:00", "2026-01-01 14:00:00", "Tune 3",
        )
        # (5) moved_toward_pass_range on failing unit id=5 (50.0 -> 12.0)
        e_pass = apply_audited_update(
            conn, 5, "s0", 12.0, "op_alice",
            "2026-01-01 12:10:00", "2026-01-01 12:30:00", "Secondary review",
        )
        # (6) neighbor_copy on id=7 copying id=8 value (15.0)
        e_copy = apply_audited_update(
            conn, 7, "s0", 15.0, "op_chen",
            "2026-01-01 14:10:00", "2026-01-01 14:30:00", "Transcription update",
        )
        conn.commit()
    finally:
        conn.close()

    train_df = pd.DataFrame(
        {
            "pass_fail": [-1] * 60,
            "s0": [10.0 + 0.05 * i for i in range(60)],
            "s1": [20.0 + 0.02 * i for i in range(60)],
        }
    )
    pass_ranges = fit_pass_ranges(train_df, ["s0", "s1"])
    # CR rule: when delta_s1 in [-1, 1], delta_s0 should stay in [-2, 2].
    rules = [
        ChangeRule(
            rule_id="CR-1",
            lhs_attrs=("s1",),
            lhs_intervals=((-1.0, 1.0),),
            rhs_attr="s0",
            rhs_interval=(-2.0, 2.0),
            support=0.8,
            confidence=0.9,
            tightness=0.2,
        )
    ]

    out = run_audit_checks(db, rules, pass_ranges, max_delay_hours=24.0, min_repeat_count=3)
    es = out["event_summary"]

    assert not es[e_benign]["flagged_combined"]
    assert "empty_reason" in es[e_empty]["checks_fired"]
    assert "late_entry" in es[e_late]["checks_fired"]
    assert "backdated_event" in es[e_back]["checks_fired"]
    for eid in (e_rep1, e_rep2, e_rep3):
        assert "repeated_edits" in es[eid]["checks_fired"]
    assert "moved_toward_pass_range" in es[e_pass]["checks_fired"]
    assert "audit_cr_violation" in es[e_pass]["checks_fired"]  # delta = -38.0 violates [-2, 2]
    assert "neighbor_copy" in es[e_copy]["checks_fired"]
    assert "audit_cr_violation" in es[e_copy]["checks_fired"]  # delta = -84.0 violates [-2, 2]
