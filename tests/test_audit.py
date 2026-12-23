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
