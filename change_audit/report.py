"""Terminal (rich), Markdown, and JSON reporters for violations and audit findings."""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from change_audit.check import TransitionCheckResult


def _fmt_intervals(intervals: list[tuple[float, float]]) -> str:
    shown = intervals[:2]
    text = " | ".join(f"[{lo:.4g}, {hi:.4g}]" for lo, hi in shown)
    if len(intervals) > 2:
        text += f" (+{len(intervals) - 2} more)"
    return text


def collect_flagged_violations(
    results: list[TransitionCheckResult],
    max_rows: int = 20,
) -> list[dict[str, Any]]:
    """Flatten top flagged transition violations into serializable rows."""
    flagged = sorted(
        (r for r in results if r.flagged and r.violations),
        key=lambda r: (-r.score, r.transition_idx),
    )
    rows: list[dict[str, Any]] = []
    for res in flagged:
        # Show the violation with the largest context weight / tightest rule first.
        top_v = max(res.violations, key=lambda v: (v.context_weight, abs(v.observed_rhs_delta)))
        row = top_v.to_dict()
        row["transition_score"] = res.score
        row["n_violated"] = res.n_violated
        row["n_applicable"] = res.n_applicable
        rows.append(row)
        if len(rows) >= max_rows:
            break
    return rows


def print_violations_table(
    results: list[TransitionCheckResult],
    title: str = "Flagged Change Rule Violations",
    max_rows: int = 20,
) -> None:
    """Print flagged transition violations with evidence to the terminal via ``rich``."""
    rows = collect_flagged_violations(results, max_rows=max_rows)
    table = Table(title=title, show_header=True, header_style="bold")
    table.add_column("Rec (prev->curr)")
    table.add_column("Check")
    table.add_column("Rule")
    table.add_column("Obs Delta", justify="right")
    table.add_column("Expected RHS")
    table.add_column("Score", justify="right")
    table.add_column("Events")
    if any(r.get("llm_note") for r in rows):
        table.add_column("Note")

    include_note = any(r.get("llm_note") for r in rows)
    for r in rows:
        expected = _fmt_intervals([tuple(iv) for iv in r["expected_rhs_intervals"]])
        events = ",".join(str(e) for e in r["event_ids"]) if r["event_ids"] else "-"
        vals = [
            f"{r['prev_record_id']}->{r['record_id']}",
            escape(str(r["check_fired"])),
            escape(str(r["rule"])),
            f"{r['observed_rhs_delta']:.4g}",
            escape(expected),
            f"{r['transition_score']:.3f} ({r['n_violated']}/{r['n_applicable']})",
            escape(events),
        ]
        if include_note:
            vals.append(escape(str(r.get("llm_note") or "")))
        table.add_row(*vals)

    Console().print(table)


def format_violations_markdown(
    results: list[TransitionCheckResult],
    max_rows: int = 15,
) -> str:
    """Render flagged violations as a Markdown table."""
    rows = collect_flagged_violations(results, max_rows=max_rows)
    if not rows:
        return "_No flagged violations._"
    lines = [
        "| Record (prev->curr) | Check | Rule | Obs Delta | Expected RHS | Score | Events |",
        "| --- | --- | --- | ---: | --- | ---: | --- |",
    ]
    for r in rows:
        expected = _fmt_intervals([tuple(iv) for iv in r["expected_rhs_intervals"]])
        events = ",".join(str(e) for e in r["event_ids"]) if r["event_ids"] else "-"
        lines.append(
            f"| {r['prev_record_id']}->{r['record_id']} | `{r['check_fired']}` | "
            f"`{r['rule']}` | {r['observed_rhs_delta']:.4g} | `{expected}` | "
            f"{r['transition_score']:.3f} ({r['n_violated']}/{r['n_applicable']}) | {events} |"
        )
    return "\n".join(lines)


def format_violations_json(results: list[TransitionCheckResult], max_rows: int = 100) -> str:
    """Render flagged violations as pretty-printed JSON."""
    return json.dumps(collect_flagged_violations(results, max_rows=max_rows), indent=2)


def print_audit_findings_table(
    findings: list[Any],
    title: str = "Flagged Audit-Trail Events",
    max_rows: int = 25,
) -> None:
    """Print audit-trail findings with evidence to the terminal via ``rich``."""
    table = Table(title=title, show_header=True, header_style="bold")
    table.add_column("Event ID(s)")
    table.add_column("Rec / Col")
    table.add_column("User")
    table.add_column("Check")
    table.add_column("Observed")
    table.add_column("Expected")
    include_note = any(getattr(f, "llm_note", None) for f in findings[:max_rows])
    if include_note:
        table.add_column("Note")

    for f in findings[:max_rows]:
        eids = ",".join(str(e) for e in f.event_ids)
        row = [
            escape(eids),
            escape(f"{f.record_id} / {f.column}"),
            escape(str(f.changed_by)),
            escape(str(f.check_fired)),
            escape(str(f.observed)),
            escape(str(f.expected)),
        ]
        if include_note:
            row.append(escape(str(f.llm_note or "")))
        table.add_row(*row)

    Console().print(table)


def format_audit_findings_markdown(findings: list[Any], max_rows: int = 15) -> str:
    """Render audit-trail findings as a Markdown table."""
    if not findings:
        return "_No audit findings._"
    lines = [
        "| Event ID(s) | Rec / Col | User | Check | Observed | Expected |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for f in findings[:max_rows]:
        eids = ",".join(str(e) for e in f.event_ids)
        lines.append(
            f"| {eids} | {f.record_id} / `{f.column}` | {f.changed_by} | "
            f"`{f.check_fired}` | {f.observed} | {f.expected} |"
        )
    return "\n".join(lines)


def format_audit_findings_json(findings: list[Any], max_rows: int = 200) -> str:
    """Render audit-trail findings as pretty-printed JSON."""
    payload = [f.to_dict() for f in findings[:max_rows]]
    return json.dumps(payload, indent=2)
