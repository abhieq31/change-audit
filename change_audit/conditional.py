"""Conditional Change Rules mined per gap bucket (and optional pass/fail)."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from change_audit.mine import ChangeRule, compute_delta_ranges, mine_change_rules


@dataclass
class ConditionalMiningResult:
    """Summary of conditional Change Rules retained over unconditional rules."""

    kept_rules: list[ChangeRule]
    all_bucket_rules: dict[str, list[ChangeRule]]
    tightened_count: int
    new_pair_count: int
    median_tightness_reduction: float
    mean_tightness_reduction: float
    bucket_stats: dict[str, dict[str, float | int]]
    runtime_seconds: float


def mine_conditional_rules(
    train_deltas: pd.DataFrame,
    sensor_cols: list[str],
    base_rules: list[ChangeRule],
    theta: float = 0.4,
    chi: float = 0.7,
    gap_threshold_hours: float = 6.0,
    tightness_margin: float = 0.05,
    min_bucket_size: int = 15,
    include_pass_fail: bool = False,
) -> ConditionalMiningResult:
    """Mine CRs inside condition buckets and keep only those tighter than unconditional rules.

    Tightness is always computed against the **full training delta ranges** so conditional
    and unconditional rule widths are directly comparable.
    """
    t0 = time.perf_counter()
    full_ranges = compute_delta_ranges(train_deltas, sensor_cols)

    # Best (tightest) unconditional rule width per (lhs_attrs, rhs_attr).
    best_base: dict[tuple[tuple[str, ...], str], float] = {}
    for r in base_rules:
        key = (r.lhs_attrs, r.rhs_attr)
        if key not in best_base or r.tightness < best_base[key]:
            best_base[key] = r.tightness

    buckets: list[tuple[str, pd.DataFrame]] = [
        (
            f"gap_hours <= {gap_threshold_hours:g}",
            train_deltas[train_deltas["gap_hours"] <= gap_threshold_hours].reset_index(drop=True),
        ),
        (
            f"gap_hours > {gap_threshold_hours:g}",
            train_deltas[train_deltas["gap_hours"] > gap_threshold_hours].reset_index(drop=True),
        ),
    ]
    if include_pass_fail and "curr_pass_fail" in train_deltas.columns:
        buckets.append(
            (
                "pass_fail == -1",
                train_deltas[train_deltas["curr_pass_fail"] == -1].reset_index(drop=True),
            )
        )
        buckets.append(
            (
                "pass_fail == 1",
                train_deltas[train_deltas["curr_pass_fail"] == 1].reset_index(drop=True),
            )
        )

    kept_rules: list[ChangeRule] = []
    all_bucket_rules: dict[str, list[ChangeRule]] = {}
    bucket_stats: dict[str, dict[str, float | int]] = {}
    tightened_reductions: list[float] = []
    new_pair_count = 0
    counter = 1

    for cond_label, bucket_df in buckets:
        n_rows = int(len(bucket_df))
        if n_rows < min_bucket_size:
            all_bucket_rules[cond_label] = []
            bucket_stats[cond_label] = {
                "rows": n_rows,
                "mined_rules": 0,
                "kept_rules": 0,
                "skipped_small": 1,
            }
            continue

        res = mine_change_rules(
            bucket_df,
            sensor_cols,
            theta=theta,
            chi=chi,
            rhs_ranges=full_ranges,
            condition=cond_label,
            rule_prefix=f"CCR-{counter}",
        )
        all_bucket_rules[cond_label] = res.rules
        kept_here = 0
        for r in res.rules:
            key = (r.lhs_attrs, r.rhs_attr)
            had_base = key in best_base
            ref_tight = best_base[key] if had_base else 1.0
            reduction = ref_tight - r.tightness
            if reduction >= tightness_margin:
                kept_rules.append(
                    ChangeRule(
                        rule_id=f"CCR-{counter:04d}",
                        lhs_attrs=r.lhs_attrs,
                        lhs_intervals=r.lhs_intervals,
                        rhs_attr=r.rhs_attr,
                        rhs_interval=r.rhs_interval,
                        support=r.support,
                        confidence=r.confidence,
                        tightness=r.tightness,
                        condition=cond_label,
                        rule_type="conditional_cr",
                    )
                )
                counter += 1
                kept_here += 1
                if had_base:
                    tightened_reductions.append(float(reduction))
                else:
                    new_pair_count += 1

        bucket_stats[cond_label] = {
            "rows": n_rows,
            "mined_rules": len(res.rules),
            "kept_rules": kept_here,
            "median_tightness": res.median_tightness,
            "skipped_small": 0,
        }

    elapsed = time.perf_counter() - t0
    if tightened_reductions:
        med_red = float(np.median(tightened_reductions))
        mean_red = float(np.mean(tightened_reductions))
    else:
        med_red = 0.0
        mean_red = 0.0

    return ConditionalMiningResult(
        kept_rules=kept_rules,
        all_bucket_rules=all_bucket_rules,
        tightened_count=len(tightened_reductions),
        new_pair_count=new_pair_count,
        median_tightness_reduction=med_red,
        mean_tightness_reduction=mean_red,
        bucket_stats=bucket_stats,
        runtime_seconds=elapsed,
    )


def merge_conditional_rules(
    base_rules: list[ChangeRule],
    cond_rules: list[ChangeRule],
) -> list[ChangeRule]:
    """Combine base and kept conditional rules (checker gives matching conditional precedence)."""
    # Deduplicate exact condition+interval copies while keeping all distinct rules.
    merged: list[ChangeRule] = list(base_rules)
    seen: set[tuple[str | None, tuple[str, ...], tuple[tuple[float, float], ...], str, tuple[float, float]]] = {  # noqa: E501
        (r.condition, r.lhs_attrs, r.lhs_intervals, r.rhs_attr, r.rhs_interval) for r in base_rules
    }
    by_cond: dict[str, list[ChangeRule]] = defaultdict(list)
    for r in cond_rules:
        sig = (r.condition, r.lhs_attrs, r.lhs_intervals, r.rhs_attr, r.rhs_interval)
        if sig not in seen:
            seen.add(sig)
            by_cond[r.condition or ""].append(r)
    for cond_key in sorted(by_cond):
        merged.extend(by_cond[cond_key])
    return merged
