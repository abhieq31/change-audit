"""Deterministic audit-trail checks combined with Change Rule checks on old->new edits."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from change_audit.mine import ChangeRule


@dataclass
class AuditFinding:
    """Evidence record for a suspicious audit-log event or edit sequence."""

    event_ids: list[int]
    record_id: int
    column: str
    changed_by: str
    check_fired: str
    rule: str
    observed: str
    expected: str
    severity: float = 1.0
    llm_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_ids": list(self.event_ids),
            "record_id": self.record_id,
            "column": self.column,
            "changed_by": self.changed_by,
            "check_fired": self.check_fired,
            "rule": self.rule,
            "observed": self.observed,
            "expected": self.expected,
            "severity": self.severity,
            "llm_note": self.llm_note,
        }


def fit_pass_ranges(
    train_df: pd.DataFrame,
    sensor_cols: list[str],
    low_q: float = 0.05,
    high_q: float = 0.95,
) -> dict[str, dict[str, float | int]]:
    """Compute passing ``[p05, p95]`` bounds, median, and unique count strictly on ``train_df``."""
    passing = train_df[train_df["pass_fail"] == -1]
    ranges: dict[str, dict[str, float | int]] = {}
    for col in sensor_cols:
        if col not in train_df.columns:
            continue
        vals = passing[col].dropna()
        if vals.empty:
            continue
        ranges[col] = {
            "low": float(vals.quantile(low_q)),
            "high": float(vals.quantile(high_q)),
            "median": float(vals.median()),
            "nunique_train": int(train_df[col].nunique(dropna=True)),
        }
    return ranges


def _dist_to_interval(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo - value
    if value > hi:
        return value - hi
    return 0.0


def run_audit_checks(
    db_path: str | Path,
    rules: list[ChangeRule],
    pass_ranges: dict[str, dict[str, float | int]],
    max_delay_hours: float = 24.0,
    min_repeat_count: int = 3,
    min_unique_for_copy: int = 50,
) -> dict[str, Any]:
    """Run all 6 deterministic audit checks plus ``audit_cr_violation`` on ``old -> new``."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Audit SQLite DB not found: {path}")

    conn = sqlite3.connect(str(path))
    try:
        log_df = pd.read_sql_query(
            'SELECT event_id, record_id, "column", old_value, new_value, '
            "changed_by, event_time, recorded_time, reason "
            "FROM audit_log ORDER BY event_id",
            conn,
        )
        meas_df = pd.read_sql_query("SELECT * FROM measurements ORDER BY id", conn)
    finally:
        conn.close()

    if log_df.empty:
        return {"findings": [], "event_summary": {}, "total_events": 0}

    meas_by_id: dict[int, dict[str, Any]] = {}
    for row in meas_df.to_dict(orient="records"):
        meas_by_id[int(row["id"])] = row

    # Group CRs that apply when all other sensors have delta = 0.0.
    zero_lhs_rules: dict[str, dict[tuple[str, ...], list[ChangeRule]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rules:
        if r.condition is not None:
            continue
        if all(lo <= 0.0 <= hi for lo, hi in r.lhs_intervals):
            zero_lhs_rules[r.rhs_attr][r.lhs_attrs].append(r)

    findings: list[AuditFinding] = []
    event_summary: dict[int, dict[str, Any]] = {}
    for eid in log_df["event_id"].astype(int).tolist():
        event_summary[eid] = {
            "flagged_audit": False,
            "flagged_cr": False,
            "flagged_combined": False,
            "checks_fired": [],
            "findings": [],
        }

    def _add_finding(finding: AuditFinding, is_cr: bool = False) -> None:
        findings.append(finding)
        for eid in finding.event_ids:
            entry = event_summary[eid]
            if is_cr:
                entry["flagged_cr"] = True
            else:
                entry["flagged_audit"] = True
            entry["flagged_combined"] = True
            if finding.check_fired not in entry["checks_fired"]:
                entry["checks_fired"].append(finding.check_fired)
            entry["findings"].append(finding)

    prev_event_time_by_record: dict[int, pd.Timestamp] = {}
    repeat_groups: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)

    for row in log_df.to_dict(orient="records"):
        eid = int(row["event_id"])
        rec_id = int(row["record_id"])
        col = str(row["column"])
        user = str(row["changed_by"])
        old_val = None if row["old_value"] is None or pd.isna(row["old_value"]) else float(
            row["old_value"]
        )
        new_val = None if row["new_value"] is None or pd.isna(row["new_value"]) else float(
            row["new_value"]
        )
        reason = "" if row["reason"] is None else str(row["reason"])
        et = pd.to_datetime(row["event_time"])
        rt = pd.to_datetime(row["recorded_time"])

        repeat_groups[(rec_id, col, user)].append(row)

        # 1. Empty reason.
        if reason.strip() == "":
            _add_finding(
                AuditFinding(
                    event_ids=[eid],
                    record_id=rec_id,
                    column=col,
                    changed_by=user,
                    check_fired="empty_reason",
                    rule="reason.strip() != ''",
                    observed=repr(reason),
                    expected="non-empty justification",
                )
            )

        # 2. Late entry.
        delay_hours = (rt - et).total_seconds() / 3600.0
        if delay_hours > max_delay_hours:
            _add_finding(
                AuditFinding(
                    event_ids=[eid],
                    record_id=rec_id,
                    column=col,
                    changed_by=user,
                    check_fired="late_entry",
                    rule=f"recorded_time - event_time <= {max_delay_hours:g}h",
                    observed=f"{delay_hours:.1f}h delay",
                    expected=f"<= {max_delay_hours:g}h",
                    severity=min(5.0, delay_hours / max_delay_hours),
                )
            )

        # 3. Back-dated event.
        meas_row = meas_by_id.get(rec_id)
        backdate_reasons: list[str] = []
        if meas_row is not None:
            meas_ts = pd.to_datetime(meas_row["ts"])
            if et < meas_ts:
                delta_h = (meas_ts - et).total_seconds() / 3600.0
                backdate_reasons.append(f"event_time {delta_h:.1f}h before measurement.ts")
        if rec_id in prev_event_time_by_record and et < prev_event_time_by_record[rec_id]:
            backdate_reasons.append("event_time earlier than previous audit event on record")
        if rt < et:
            backdate_reasons.append("recorded_time earlier than event_time")
        if backdate_reasons:
            _add_finding(
                AuditFinding(
                    event_ids=[eid],
                    record_id=rec_id,
                    column=col,
                    changed_by=user,
                    check_fired="backdated_event",
                    rule="event_time >= measurement.ts and monotonic; recorded_time >= event_time",
                    observed="; ".join(backdate_reasons),
                    expected="non-retroactive timestamps",
                )
            )
        prev_event_time_by_record[rec_id] = max(
            et, prev_event_time_by_record.get(rec_id, et)
        )

        # 5. Failing unit overwritten toward passing range.
        pr = pass_ranges.get(col)
        if meas_row is not None and pr is not None and old_val is not None and new_val is not None:
            if int(meas_row["pass_fail"]) == 1:
                lo, hi = float(pr["low"]), float(pr["high"])
                old_dist = _dist_to_interval(old_val, lo, hi)
                new_dist = _dist_to_interval(new_val, lo, hi)
                if old_dist > 0.0 and new_dist <= 0.5 * old_dist:
                    _add_finding(
                        AuditFinding(
                            event_ids=[eid],
                            record_id=rec_id,
                            column=col,
                            changed_by=user,
                            check_fired="moved_toward_pass_range",
                            rule="failed unit edit should not move out-of-range value into pass",
                            observed=f"{old_val:.4g} -> {new_val:.4g} (dist {old_dist:.3g}->{new_dist:.3g})",  # noqa: E501
                            expected=f"pass [p05, p95] = [{lo:.4g}, {hi:.4g}]",
                            severity=2.0,
                        )
                    )

        # 6. Neighbor copy on continuous column.
        if (
            old_val is not None
            and new_val is not None
            and pr is not None
            and int(pr.get("nunique_train", 0)) >= min_unique_for_copy
            and abs(new_val - old_val) > 1e-6
        ):
            for nbr_id in (rec_id - 1, rec_id + 1):
                nbr = meas_by_id.get(nbr_id)
                if nbr is None or col not in nbr or nbr[col] is None or pd.isna(nbr[col]):
                    continue
                nbr_val = float(nbr[col])
                if abs(new_val - nbr_val) <= 1e-9 and abs(old_val - nbr_val) > 1e-9:
                    _add_finding(
                        AuditFinding(
                            event_ids=[eid],
                            record_id=rec_id,
                            column=col,
                            changed_by=user,
                            check_fired="neighbor_copy",
                            rule="continuous reading should not copy adjacent record exactly",
                            observed=f"{old_val:.4g} -> {new_val:.4g} (== record {nbr_id})",
                            expected=f"independent measurement (diff from {nbr_id})",
                            severity=1.5,
                        )
                    )
                    break

        # 7. CR check on old -> new delta (assuming other columns unchanged: delta=0).
        if old_val is not None and new_val is not None and col in zero_lhs_rules:
            edit_delta = new_val - old_val
            violated_candidates: list[tuple[float, ChangeRule, list[tuple[float, float]]]] = []
            for lhs_attrs, grp in zero_lhs_rules[col].items():
                if any(
                    r.rhs_interval[0] <= edit_delta <= r.rhs_interval[1] for r in grp
                ):
                    continue
                rep = min(grp, key=lambda r: r.tightness)
                ivs: list[tuple[float, float]] = []
                for r in grp:
                    if r.rhs_interval not in ivs:
                        ivs.append(r.rhs_interval)
                violated_candidates.append((rep.tightness, rep, ivs))
            if violated_candidates:
                violated_candidates.sort(key=lambda item: item[0])
                _, rep, ivs = violated_candidates[0]
                iv_text = " | ".join(f"[{lo:.4g}, {hi:.4g}]" for lo, hi in ivs[:2])
                _add_finding(
                    AuditFinding(
                        event_ids=[eid],
                        record_id=rec_id,
                        column=col,
                        changed_by=user,
                        check_fired="audit_cr_violation",
                        rule=rep.format_rule(),
                        observed=f"delta={edit_delta:.4g} ({old_val:.4g}->{new_val:.4g})",
                        expected=iv_text,
                        severity=1.0,
                    ),
                    is_cr=True,
                )

    # 4. Repeated edits by same user on same (record_id, column).
    for (rec_id, col, user), grp_rows in repeat_groups.items():
        if len(grp_rows) >= min_repeat_count:
            eids = [int(r["event_id"]) for r in grp_rows]
            first_v = grp_rows[0]["old_value"]
            last_v = grp_rows[-1]["new_value"]
            _add_finding(
                AuditFinding(
                    event_ids=eids,
                    record_id=rec_id,
                    column=col,
                    changed_by=user,
                    check_fired="repeated_edits",
                    rule=f"edits per (record, column, user) < {min_repeat_count}",
                    observed=f"{len(grp_rows)} edits ({first_v:.4g} -> {last_v:.4g})",
                    expected=f"< {min_repeat_count} edits",
                    severity=1.5,
                )
            )

    return {
        "findings": findings,
        "event_summary": event_summary,
        "total_events": int(len(log_df)),
    }
