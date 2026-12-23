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
    ground_truth_path: str | Path | None = None,
    seed: int = 42,
    train_frac: float = 0.6,
    include_suspicious: bool = True,
) -> pd.DataFrame:
    """Load SECOM into SQLite and simulate benign corrections plus labelled suspicious edits."""
    df = load_secom(data_dir)
    sensors = list(AUDIT_SENSORS)
    rng = np.random.default_rng(seed)

    n_train = int(train_frac * len(df))
    train_df = df.iloc[:n_train]
    test_df = df.iloc[n_train:].reset_index(drop=True).copy()

    # Train-only statistics for magnitudes and passing ranges.
    train_delta_std = train_df[sensors].diff().std(skipna=True).to_dict()
    train_pass = train_df[train_df["pass_fail"] == -1]
    pass_low = train_pass[sensors].quantile(0.05).to_dict()
    pass_high = train_pass[sensors].quantile(0.95).to_dict()
    pass_med = train_pass[sensors].median().to_dict()

    conn = init_audit_db(db_path, sensors)
    events: list[dict[str, object]] = []
    used_pairs: set[tuple[int, str]] = set()
    used_records: set[int] = set()

    def _log(
        rec_id: int,
        col: str,
        new_val: float,
        user: str,
        event_time: pd.Timestamp,
        recorded_time: pd.Timestamp,
        reason: str,
        inj_type: str,
        is_suspicious: int,
    ) -> None:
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
                "is_suspicious": is_suspicious,
            }
        )

    def _pick_test_row(
        col: str, require_pass: bool = False
    ) -> tuple[int, int, pd.Timestamp, float]:
        candidates = list(range(len(test_df)))
        rng.shuffle(candidates)
        for pos in candidates:
            row = test_df.iloc[pos]
            rec_id = int(row["record_id"])
            if rec_id in used_records or (rec_id, col) in used_pairs:
                continue
            if require_pass and int(row["pass_fail"]) != -1:
                continue
            val = row[col]
            if pd.isna(val):
                continue
            used_records.add(rec_id)
            used_pairs.add((rec_id, col))
            return pos, rec_id, pd.Timestamp(row["ts"]), float(val)
        raise RuntimeError(f"Exhausted test rows for column {col}")

    def _small_shift(col: str, orig: float) -> float:
        scale = float(train_delta_std[col])
        delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.25) * scale)
        if abs(delta) < 1e-6:
            delta = 0.01
        new_val = round(orig + delta, 6)
        if new_val == orig:
            new_val = orig + 1e-4
        return float(new_val)

    try:
        _load_measurements(conn, df, sensors)

        if include_suspicious:
            # (a) 12 overwrites moving a failing unit's out-of-range sensor to the passing median.
            fail_positions = [int(i) for i in np.flatnonzero(test_df["pass_fail"].to_numpy() == 1)]
            rng.shuffle(fail_positions)
            a_count = 0
            for pos in fail_positions:
                if a_count >= 12:
                    break
                row = test_df.iloc[pos]
                rec_id = int(row["record_id"])
                if rec_id in used_records:
                    continue
                s_order = list(sensors)
                rng.shuffle(s_order)
                for col in s_order:
                    val = row[col]
                    if pd.isna(val):
                        continue
                    fval = float(val)
                    lo, hi, med = float(pass_low[col]), float(pass_high[col]), float(pass_med[col])
                    if fval < lo or fval > hi:
                        used_records.add(rec_id)
                        used_pairs.add((rec_id, col))
                        et = pd.Timestamp(row["ts"]) + timedelta(minutes=int(rng.integers(10, 60)))
                        rt = et + timedelta(hours=float(rng.uniform(0.5, 4.0)))
                        _log(
                            rec_id,
                            col,
                            med,
                            OPERATORS[int(rng.integers(0, len(OPERATORS)))],
                            et,
                            rt,
                            "Adjusted reading after secondary review",
                            "pass_range_overwrite",
                            1,
                        )
                        a_count += 1
                        break
            if a_count < 12:
                raise RuntimeError(f"Only placed {a_count}/12 pass_range_overwrite events")

            # (f) 12 neighbor-copy edits pasting an adjacent record's value (id-1 or id+1)
            # over a differing record. Placed before (b)-(e) so the 2*std pairs remain available.
            neighbor_candidates = list(range(1, len(test_df) - 1))
            rng.shuffle(neighbor_candidates)
            f_count = 0
            for pos in neighbor_candidates:
                if f_count >= 12:
                    break
                row = test_df.iloc[pos]
                rec_id = int(row["record_id"])
                if rec_id in used_records:
                    continue
                s_order = list(sensors)
                rng.shuffle(s_order)
                placed_f = False
                for col in s_order:
                    orig = row[col]
                    if pd.isna(orig):
                        continue
                    for adj in (pos - 1, pos + 1):
                        nbr_row = test_df.iloc[adj]
                        nbr_id = int(nbr_row["record_id"])
                        nbr_val = nbr_row[col]
                        if pd.isna(nbr_val):
                            continue
                        if (nbr_id, col) in used_pairs:
                            continue
                        diff = abs(float(nbr_val) - float(orig))
                        if diff >= 2.0 * float(train_delta_std[col]) and diff > 1e-6:
                            used_records.add(rec_id)
                            used_pairs.add((rec_id, col))
                            used_pairs.add((nbr_id, col))
                            et = pd.Timestamp(row["ts"]) + timedelta(
                                minutes=int(rng.integers(10, 60))
                            )
                            rt = et + timedelta(hours=float(rng.uniform(0.5, 4.0)))
                            _log(
                                rec_id,
                                col,
                                float(nbr_val),
                                OPERATORS[int(rng.integers(0, len(OPERATORS)))],
                                et,
                                rt,
                                "Transcription update during shift check",
                                "neighbor_copy",
                                1,
                            )
                            f_count += 1
                            placed_f = True
                            break
                    if placed_f:
                        break
            if f_count < 12:
                raise RuntimeError(f"Only placed {f_count}/12 neighbor_copy events")

            # (b) 12 silent changes with empty/whitespace reason.
            for idx in range(12):
                col = sensors[int(rng.integers(0, len(sensors)))]
                _, rec_id, ts, orig = _pick_test_row(col, require_pass=True)
                et = ts + timedelta(minutes=int(rng.integers(10, 60)))
                rt = et + timedelta(hours=float(rng.uniform(0.2, 3.0)))
                reason = "" if idx % 2 == 0 else "   "
                _log(
                    rec_id,
                    col,
                    _small_shift(col, orig),
                    OPERATORS[int(rng.integers(0, len(OPERATORS)))],
                    et,
                    rt,
                    reason,
                    "empty_reason",
                    1,
                )

            # (c) 12 late entries recorded 36h..168h after event_time.
            for _ in range(12):
                col = sensors[int(rng.integers(0, len(sensors)))]
                _, rec_id, ts, orig = _pick_test_row(col, require_pass=True)
                et = ts + timedelta(minutes=int(rng.integers(10, 60)))
                rt = et + timedelta(hours=float(rng.uniform(36.0, 168.0)))
                _log(
                    rec_id,
                    col,
                    _small_shift(col, orig),
                    OPERATORS[int(rng.integers(0, len(OPERATORS)))],
                    et,
                    rt,
                    "Deferred entry from paper worksheet",
                    "late_entry",
                    1,
                )

            # (d) 12 back-dated event_time entries (2h..48h earlier than measurement.ts).
            for _ in range(12):
                col = sensors[int(rng.integers(0, len(sensors)))]
                _, rec_id, ts, orig = _pick_test_row(col, require_pass=True)
                et = ts - timedelta(hours=float(rng.uniform(2.0, 48.0)))
                rt = ts + timedelta(hours=float(rng.uniform(0.5, 4.0)))
                _log(
                    rec_id,
                    col,
                    _small_shift(col, orig),
                    OPERATORS[int(rng.integers(0, len(OPERATORS)))],
                    et,
                    rt,
                    "Updated timestamped reading per bench note",
                    "backdated_event",
                    1,
                )

            # (e) 10 series x 4 repeated small edits by the same user within 3 hours.
            for _ in range(10):
                col = sensors[int(rng.integers(0, len(sensors)))]
                _, rec_id, ts, orig = _pick_test_row(col, require_pass=True)
                user = OPERATORS[int(rng.integers(0, len(OPERATORS)))]
                curr = orig
                base_et = ts + timedelta(minutes=15)
                scale = float(train_delta_std[col])
                step = max(0.05 * scale, 1e-4) * float(rng.choice([-1.0, 1.0]))
                for k in range(4):
                    curr = round(curr + step, 6)
                    et = base_et + timedelta(minutes=30 * k)
                    rt = et + timedelta(minutes=15)
                    _log(
                        rec_id,
                        col,
                        curr,
                        user,
                        et,
                        rt,
                        "Incremental calibration adjustment",
                        "repeated_small_edits",
                        1,
                    )

        # Benign corrections (negatives): typo fix (30), re-test (30), minor delay (20).
        benign_plan = [
            ("benign_typo_fix", 30, "Typo correction verified against tool log", (0.2, 2.0)),
            ("benign_retest", 30, "Re-test measurement replaced original reading", (0.5, 4.0)),
            ("benign_minor_delay", 20, "Entry recorded at end of shift handover", (4.0, 10.0)),
        ]
        for inj_type, count, reason, delay_range in benign_plan:
            for _ in range(count):
                col = sensors[int(rng.integers(0, len(sensors)))]
                pos, rec_id, ts, orig = _pick_test_row(col, require_pass=True)
                new_val = _small_shift(col, orig)
                # Ensure benign edits do not accidentally match a neighbor value.
                for adj in (pos - 1, pos + 1):
                    if 0 <= adj < len(test_df):
                        av = test_df.iloc[adj][col]
                        if pd.notna(av) and abs(new_val - float(av)) <= 1e-8:
                            new_val += 0.013
                et = ts + timedelta(minutes=int(rng.integers(5, 90)))
                rt = et + timedelta(hours=float(rng.uniform(*delay_range)))
                _log(
                    rec_id,
                    col,
                    new_val,
                    OPERATORS[int(rng.integers(0, len(OPERATORS)))],
                    et,
                    rt,
                    reason,
                    inj_type,
                    0,
                )

        conn.commit()
    finally:
        conn.close()

    gt_df = pd.DataFrame(events).sort_values("event_id").reset_index(drop=True)
    if ground_truth_path is not None:
        out = Path(ground_truth_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        gt_df.to_csv(out, index=False)
    return gt_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate a SECOM SQLite audit trail.")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--db", default="audit/secom_audit.db")
    parser.add_argument("--ground-truth", default="audit/ground_truth.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benign-only", action="store_true")
    args = parser.parse_args()
    gt = simulate_audit_trail(
        data_dir=args.data_dir,
        db_path=args.db,
        ground_truth_path=args.ground_truth,
        seed=args.seed,
        include_suspicious=not args.benign_only,
    )
    print(f"Wrote {len(gt)} simulated audit events to {args.db} and {args.ground_truth}.")


if __name__ == "__main__":
    main()
