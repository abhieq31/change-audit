"""Synthetic audit-trail simulator built on top of SECOM measurements."""

from __future__ import annotations

import argparse
import sqlite3
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from change_audit.load import load_secom

AUDIT_SENSORS: tuple[str, ...] = (
    "s16",
    "s67",
    "s148",
    "s163",
    "s164",
    "s165",
    "s196",
    "s197",
    "s199",
    "s205",
    "s207",
    "s298",
    "s332",
    "s333",
    "s335",
    "s339",
    "s341",
    "s343",
    "s425",
    "s477",
)

OPERATORS: tuple[str, ...] = ("op_alice", "op_bob", "op_chen", "op_diaz")
SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def _fmt_ts(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def init_audit_db(
    db_path: str | Path,
    sensor_cols: list[str] | tuple[str, ...] | None = None,
) -> sqlite3.Connection:
    """Create a fresh SQLite audit database with append-only ``audit_log`` triggers."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    conn = sqlite3.connect(str(target))
    conn.execute("PRAGMA foreign_keys = ON;")

    if sensor_cols is None or tuple(sensor_cols) == AUDIT_SENSORS:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        return conn

    # Minimal schema helper for unit tests with custom sensor columns.
    cols_ddl = ",\n    ".join(f"{col} REAL" for col in sensor_cols)
    ddl = [
        f"""
        CREATE TABLE measurements (
            id INTEGER PRIMARY KEY,
            ts TEXT NOT NULL,
            pass_fail INTEGER NOT NULL,
            {cols_ddl}
        );
        """,
        """
        CREATE TABLE _audit_context (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            changed_by TEXT NOT NULL,
            event_time TEXT NOT NULL,
            recorded_time TEXT NOT NULL,
            reason TEXT NOT NULL
        );
        """,
        """
        INSERT INTO _audit_context (singleton, changed_by, event_time, recorded_time, reason)
        VALUES (1, 'system', '', '', 'initial');
        """,
        """
        CREATE TABLE audit_log (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            record_id INTEGER NOT NULL,
            "column" TEXT NOT NULL,
            old_value REAL,
            new_value REAL,
            changed_by TEXT NOT NULL,
            event_time TEXT NOT NULL,
            recorded_time TEXT NOT NULL,
            reason TEXT NOT NULL,
            FOREIGN KEY (record_id) REFERENCES measurements(id)
        );
        """,
        """
        CREATE TRIGGER audit_log_no_update
        BEFORE UPDATE ON audit_log
        BEGIN
            SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is forbidden');
        END;
        """,
        """
        CREATE TRIGGER audit_log_no_delete
        BEFORE DELETE ON audit_log
        BEGIN
            SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is forbidden');
        END;
        """,
    ]
    for col in sensor_cols:
        ddl.append(
            f"""
            CREATE TRIGGER trg_audit_{col}
            AFTER UPDATE OF {col} ON measurements
            WHEN OLD.{col} IS NOT NEW.{col}
            BEGIN
                INSERT INTO audit_log (
                    record_id, "column", old_value, new_value,
                    changed_by, event_time, recorded_time, reason
                )
                SELECT NEW.id, '{col}', OLD.{col}, NEW.{col},
                       changed_by, event_time, recorded_time, reason
                FROM _audit_context WHERE singleton = 1;
            END;
            """
        )
    conn.executescript("\n".join(ddl))
    return conn


def apply_audited_update(
    conn: sqlite3.Connection,
    record_id: int,
    column: str,
    new_value: float,
    changed_by: str,
    event_time: str,
    recorded_time: str,
    reason: str,
) -> int:
    """Update a measurement column under ``_audit_context`` so the trigger records it."""
    conn.execute(
        """
        UPDATE _audit_context
        SET changed_by = ?, event_time = ?, recorded_time = ?, reason = ?
        WHERE singleton = 1
        """,
        (changed_by, event_time, recorded_time, reason),
    )
    conn.execute(
        f"UPDATE measurements SET {column} = ? WHERE id = ?",
        (float(new_value), int(record_id)),
    )
    row = conn.execute("SELECT MAX(event_id) FROM audit_log").fetchone()
    assert row is not None and row[0] is not None
    return int(row[0])


def _load_measurements(conn: sqlite3.Connection, df: pd.DataFrame, sensors: list[str]) -> None:
    col_list = ["id", "ts", "pass_fail", *sensors]
    placeholders = ", ".join(["?"] * len(col_list))
    sql = f"INSERT INTO measurements ({', '.join(col_list)}) VALUES ({placeholders})"
    records = []
    for _, row in df.iterrows():
        vals: list[object] = [
            int(row["record_id"]),
            _fmt_ts(pd.Timestamp(row["ts"])),
            int(row["pass_fail"]),
        ]
        for s in sensors:
            v = row[s]
            vals.append(None if pd.isna(v) else float(v))
        records.append(tuple(vals))
    conn.executemany(sql, records)


def simulate_audit_trail(
    data_dir: str | Path = "data/raw",
    db_path: str | Path = "audit/secom_audit.db",
    seed: int = 42,
    train_frac: float = 0.6,
) -> pd.DataFrame:
    """Load SECOM into SQLite and simulate deterministic benign corrections."""
    df = load_secom(data_dir)
    sensors = list(AUDIT_SENSORS)
    rng = np.random.default_rng(seed)

    n_train = int(train_frac * len(df))
    train_df = df.iloc[:n_train]
    test_df = df.iloc[n_train:].copy()

    # Use training-split delta standard deviation for realistic correction magnitudes.
    train_delta_std = train_df[sensors].diff().std(skipna=True).to_dict()

    conn = init_audit_db(db_path, sensors)
    try:
        _load_measurements(conn, df, sensors)

        test_indices = list(range(len(test_df)))
        rng.shuffle(test_indices)
        cursor = 0
        events: list[dict[str, object]] = []

        def _next_valid(col: str) -> tuple[int, pd.Timestamp, float]:
            nonlocal cursor
            while cursor < len(test_indices):
                pos = test_indices[cursor]
                cursor += 1
                row = test_df.iloc[pos]
                val = row[col]
                if pd.notna(val):
                    return int(row["record_id"]), pd.Timestamp(row["ts"]), float(val)
            raise RuntimeError(f"Exhausted test rows searching for valid {col}")

        # Benign corrections: typo fix (30), re-test replacement (30), minor delay (20).
        benign_plan = [
            ("benign_typo_fix", 30, "Typo correction verified against tool log", (0.2, 2.0)),
            ("benign_retest", 30, "Re-test measurement replaced original reading", (0.5, 4.0)),
            ("benign_minor_delay", 20, "Entry recorded at end of shift handover", (4.0, 10.0)),
        ]
        for inj_type, count, reason, delay_range in benign_plan:
            for _ in range(count):
                col = sensors[int(rng.integers(0, len(sensors)))]
                rec_id, ts, old_val = _next_valid(col)
                scale = float(train_delta_std[col])
                delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.25) * scale)
                if abs(delta) < 1e-6:
                    delta = 0.01
                new_val = round(old_val + delta, 6)
                if new_val == old_val:
                    new_val = old_val + 1e-4
                event_time = ts + timedelta(minutes=int(rng.integers(5, 90)))
                delay_hours = float(rng.uniform(*delay_range))
                recorded_time = event_time + timedelta(hours=delay_hours)
                user = OPERATORS[int(rng.integers(0, len(OPERATORS)))]
                eid = apply_audited_update(
                    conn,
                    record_id=rec_id,
                    column=col,
                    new_value=new_val,
                    changed_by=user,
                    event_time=_fmt_ts(event_time),
                    recorded_time=_fmt_ts(recorded_time),
                    reason=reason,
                )
                events.append(
                    {
                        "event_id": eid,
                        "record_id": rec_id,
                        "column": col,
                        "injection_type": inj_type,
                        "is_suspicious": 0,
                    }
                )

        conn.commit()
    finally:
        conn.close()

    return pd.DataFrame(events)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate a SECOM SQLite audit trail.")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--db", default="audit/secom_audit.db")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    gt = simulate_audit_trail(data_dir=args.data_dir, db_path=args.db, seed=args.seed)
    print(f"Wrote {len(gt)} simulated audit events to {args.db}.")


if __name__ == "__main__":
    main()
