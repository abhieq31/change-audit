"""Check new consecutive changes against mined Change Rules and collect violation evidence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from change_audit.context import ContextScores
from change_audit.mine import ChangeRule


@dataclass
class Violation:
    """Evidence record for a single violated Change Rule group at one transition."""

    transition_idx: int
    prev_record_id: int
    record_id: int
    ts: str
    gap_hours: float
    check_fired: str
    rule_id: str
    rule: str
    lhs_attrs: tuple[str, ...]
    observed_lhs_deltas: dict[str, float]
    rhs_attr: str
    observed_rhs_delta: float
    expected_rhs_intervals: list[tuple[float, float]]
    event_ids: list[int] = field(default_factory=list)
    beta: float | None = None
    context_weight: float = 1.0
    context_attrs: list[str] = field(default_factory=list)
    llm_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_idx": self.transition_idx,
            "prev_record_id": self.prev_record_id,
            "record_id": self.record_id,
            "ts": self.ts,
            "gap_hours": self.gap_hours,
            "event_ids": list(self.event_ids),
            "check_fired": self.check_fired,
            "rule_id": self.rule_id,
            "rule": self.rule,
            "lhs_attrs": list(self.lhs_attrs),
            "observed_lhs_deltas": dict(self.observed_lhs_deltas),
            "rhs_attr": self.rhs_attr,
            "observed_rhs_delta": self.observed_rhs_delta,
            "expected_rhs_intervals": [list(iv) for iv in self.expected_rhs_intervals],
            "beta": self.beta,
            "context_weight": self.context_weight,
            "context_attrs": list(self.context_attrs),
            "llm_note": self.llm_note,
        }


@dataclass
class TransitionCheckResult:
    """Aggregated rule-checking score and violations for one consecutive transition."""

    transition_idx: int
    prev_record_id: int
    curr_record_id: int
    ts: str
    gap_hours: float
    n_applicable: int
    n_violated: int
    score: float
    flagged: bool
    violations: list[Violation]


def condition_matches(condition: str | None, gap_hours: float, pass_fail: int | None) -> bool:
    """Evaluate a Change Rule's optional condition bucket against one transition."""
    if not condition:
        return True
    cond = condition.strip()
    if cond.startswith("gap_hours <= "):
        return gap_hours <= float(cond.split("<=")[1].strip())
    if cond.startswith("gap_hours > "):
        return gap_hours > float(cond.split(">")[1].strip())
    if cond.startswith("pass_fail == "):
        if pass_fail is None:
            return False
        return int(pass_fail) == int(cond.split("==")[1].strip())
    raise ValueError(f"Unsupported rule condition: {condition!r}")


def check_transitions(
    delta_df: pd.DataFrame,
    rules: list[ChangeRule],
    threshold: float | None = None,
    context_scores: ContextScores | None = None,
    use_beta: bool = False,
) -> list[TransitionCheckResult]:
    """Check every transition in ``delta_df`` against ``rules`` and return detailed evidence."""
    n = len(delta_df)
    if n == 0:
        return []

    prev_ids = delta_df["prev_record_id"].to_numpy(dtype=int)
    curr_ids = delta_df["curr_record_id"].to_numpy(dtype=int)
    curr_ts = delta_df["curr_ts"].astype(str).to_numpy()
    gaps = delta_df["gap_hours"].to_numpy(dtype=float)
    pf_arr = (
        delta_df["curr_pass_fail"].to_numpy(dtype=int)
        if "curr_pass_fail" in delta_df.columns
        else None
    )

    # Pre-group rules by (lhs_attrs, rhs_attr) and pull numpy arrays for fast checking.
    grouped_rules: dict[tuple[tuple[str, ...], str], list[ChangeRule]] = defaultdict(list)
    used_attrs: set[str] = set()
    for rule in rules:
        grouped_rules[(rule.lhs_attrs, rule.rhs_attr)].append(rule)
        used_attrs.update(rule.lhs_attrs)
        used_attrs.add(rule.rhs_attr)

    delta_arrays: dict[str, np.ndarray] = {}
    for attr in used_attrs:
        dcol = f"delta_{attr}"
        if dcol in delta_df.columns:
            delta_arrays[attr] = delta_df[dcol].to_numpy(dtype=float)

    results: list[TransitionCheckResult] = []
    for k in range(n):
        gap_k = float(gaps[k])
        pf_k = int(pf_arr[k]) if pf_arr is not None else None
        n_applicable = 0
        n_violated = 0
        weighted_violations = 0.0
        violations: list[Violation] = []

        for (lhs_attrs, rhs_attr), grp in grouped_rules.items():
            if rhs_attr not in delta_arrays:
                continue
            rhs_val = float(delta_arrays[rhs_attr][k])
            if not np.isfinite(rhs_val):
                continue
            if any(a not in delta_arrays for a in lhs_attrs):
                continue

            lhs_vals = [float(delta_arrays[a][k]) for a in lhs_attrs]
            if not all(np.isfinite(v) for v in lhs_vals):
                continue

            applicable: list[ChangeRule] = []
            for r in grp:
                if not condition_matches(r.condition, gap_k, pf_k):
                    continue
                if all(lo <= v <= hi for v, (lo, hi) in zip(lhs_vals, r.lhs_intervals)):
                    applicable.append(r)

            if not applicable:
                continue

            cond_applicable = [r for r in applicable if r.condition is not None]
            if cond_applicable:
                applicable = cond_applicable

            n_applicable += 1
            satisfied = any(
                r.rhs_interval[0] <= rhs_val <= r.rhs_interval[1] for r in applicable
            )
            if satisfied:
                continue

            n_violated += 1
            beta_val: float | None = None
            cw = 1.0
            ctx_attrs: list[str] = []
            if context_scores is not None and rhs_attr in context_scores.beta:
                raw_b = float(context_scores.beta[rhs_attr][k])
                if np.isfinite(raw_b):
                    beta_val = raw_b
                cw = float(context_scores.weights[rhs_attr][k])
                ctx_attrs = list(context_scores.context_attrs.get(rhs_attr, []))

            eff_weight = cw if use_beta else 1.0
            weighted_violations += eff_weight

            # Deduplicate expected RHS intervals for clean reporting.
            expected_ivs: list[tuple[float, float]] = []
            for r in applicable:
                if r.rhs_interval not in expected_ivs:
                    expected_ivs.append(r.rhs_interval)

            rep = min(applicable, key=lambda r: r.tightness)
            if any(r.condition for r in applicable):
                fired = "conditional_cr"
            elif len(lhs_attrs) > 1:
                fired = "multi_antecedent_cr"
            else:
                fired = "cr"
            if use_beta and cw < 0.999:
                fired = f"{fired}+beta"

            violations.append(
                Violation(
                    transition_idx=k,
                    prev_record_id=int(prev_ids[k]),
                    record_id=int(curr_ids[k]),
                    ts=str(curr_ts[k]),
                    gap_hours=gap_k,
                    check_fired=fired,
                    rule_id=rep.rule_id,
                    rule=rep.format_rule(),
                    lhs_attrs=lhs_attrs,
                    observed_lhs_deltas={a: v for a, v in zip(lhs_attrs, lhs_vals)},
                    rhs_attr=rhs_attr,
                    observed_rhs_delta=rhs_val,
                    expected_rhs_intervals=expected_ivs,
                    beta=beta_val,
                    context_weight=cw,
                    context_attrs=ctx_attrs,
                )
            )

        score = (
            (weighted_violations / n_applicable) if (use_beta and n_applicable > 0)
            else (n_violated / n_applicable if n_applicable > 0 else 0.0)
        )
        flagged = bool(threshold is not None and score >= threshold and n_violated > 0)
        results.append(
            TransitionCheckResult(
                transition_idx=k,
                prev_record_id=int(prev_ids[k]),
                curr_record_id=int(curr_ids[k]),
                ts=str(curr_ts[k]),
                gap_hours=gap_k,
                n_applicable=n_applicable,
                n_violated=n_violated,
                score=float(score),
                flagged=flagged,
                violations=violations,
            )
        )

    return results


def calibrate_threshold(
    train_results: list[TransitionCheckResult],
    quantile: float = 0.95,
) -> float:
    """Calibrate binary flagging threshold strictly from training-split scores."""
    if not train_results:
        return 1e-9
    scores = np.array([r.score for r in train_results], dtype=float)
    q_val = float(np.quantile(scores, quantile))
    return max(q_val, 1e-9)


def apply_threshold(
    results: list[TransitionCheckResult],
    threshold: float,
) -> list[TransitionCheckResult]:
    """Return ``results`` with ``flagged`` updated according to ``threshold``."""
    for res in results:
        res.flagged = bool(res.score >= threshold and res.n_violated > 0)
    return results
