"""Two-attribute multi-antecedent Change Rule discovery built on CR-Miner bitsets."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from change_audit.mine import ChangeRule, MiningResult, VendorDifferentialFunction


@dataclass
class MultiAntecedentResult:
    """Summary of 2-attribute antecedent CRs retained over single-antecedent rules."""

    added_rules: list[ChangeRule]
    pairs_evaluated: int
    median_tightness: float
    median_tightness_gain: float
    runtime_seconds: float


def _strictly_contains(outer: tuple[float, float], inner: tuple[float, float]) -> bool:
    return outer[0] <= inner[0] and outer[1] >= inner[1] and outer != inner


def _rank_lhs_pairs(
    train_deltas: pd.DataFrame,
    sensor_cols: list[str],
    max_lhs_pairs: int,
) -> list[tuple[str, str]]:
    """Rank distinct sensor pairs deterministically by absolute train delta correlation."""
    active = [c for c in sensor_cols if f"delta_{c}" in train_deltas.columns]
    if len(active) < 2:
        return []
    dcols = [f"delta_{c}" for c in active]
    corr = train_deltas[dcols].corr(min_periods=10).abs().fillna(0.0).to_numpy()
    ranked: list[tuple[float, str, str]] = []
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            ranked.append((float(corr[i, j]), active[i], active[j]))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [(a, b) for _, a, b in ranked[:max_lhs_pairs]]


def mine_multi_antecedent_rules(
    train_deltas: pd.DataFrame,
    sensor_cols: list[str],
    base_mining: MiningResult,
    theta: float = 0.4,
    chi: float = 0.7,
    tightness_margin: float = 0.02,
    max_lhs_pairs: int = 100,
) -> MultiAntecedentResult:
    """Discover 2-attribute antecedent CRs ``(X1, X2) -> Y`` tighter than single antecedents."""
    t0 = time.perf_counter()
    m = len(train_deltas)
    if m == 0 or len(sensor_cols) < 3:
        return MultiAntecedentResult([], 0, 1.0, 0.0, time.perf_counter() - t0)

    tau = math.ceil(theta * m)
    psi = base_mining.psi
    bitsets = base_mining.bitsets
    rhs_ranges = base_mining.rhs_ranges

    # Best single-antecedent tightness per (X, Y).
    best_single: dict[tuple[str, str], float] = {}
    for r in base_mining.rules:
        if len(r.lhs_attrs) == 1:
            key = (r.lhs_attrs[0], r.rhs_attr)
            if key not in best_single or r.tightness < best_single[key]:
                best_single[key] = r.tightness

    # Reuse vendored longest_consecutive_segment helper.
    first_dcol = f"delta_{sensor_cols[0]}"
    helper = VendorDifferentialFunction(train_deltas[[first_dcol]].reset_index(drop=True))

    candidate_pairs = _rank_lhs_pairs(train_deltas, sensor_cols, max_lhs_pairs=max_lhs_pairs)
    added_rules: list[ChangeRule] = []
    gains: list[float] = []
    counter = 1
    pairs_evaluated = 0

    for x1, x2 in candidate_pairs:
        d1, d2 = f"delta_{x1}", f"delta_{x2}"
        entries1 = psi.get(d1, [])
        entries2 = psi.get(d2, [])
        if not entries1 or not entries2:
            continue
        pairs_evaluated += 1

        for e1 in entries1:
            iv1 = e1["interval"]
            b1 = bitsets[d1][iv1]
            for e2 in entries2:
                iv2 = e2["interval"]
                b2 = bitsets[d2][iv2]
                b12 = b1 & b2
                max_seg, start_idx = helper.longest_consecutive_segment(b12, tau)
                if max_seg < tau:
                    continue
                end_idx = start_idx + max_seg

                for y in sensor_cols:
                    if y == x1 or y == x2:
                        continue
                    dy = f"delta_{y}"
                    entries_y = psi.get(dy, [])
                    if not entries_y:
                        continue

                    qualifying: list[dict[str, float | tuple[float, float]]] = []
                    for ey in entries_y:
                        iv_y = ey["interval"]
                        by = bitsets[dy][iv_y]
                        overlap = int(np.count_nonzero(by[start_idx:end_idx]))
                        if overlap == 0:
                            continue
                        conf = overlap / max_seg
                        if conf >= chi:
                            supp = float(np.count_nonzero(b12 & by)) / m
                            qualifying.append(
                                {
                                    "iv_y": iv_y,
                                    "conf": conf,
                                    "supp": supp,
                                }
                            )

                    if not qualifying:
                        continue

                    ref_tight = min(
                        best_single.get((x1, y), 1.0),
                        best_single.get((x2, y), 1.0),
                    )
                    y_range = rhs_ranges.get(y, 0.0)
                    for cand in qualifying:
                        iv_y = cand["iv_y"]
                        assert isinstance(iv_y, tuple)
                        is_minimal = not any(
                            _strictly_contains(iv_y, other["iv_y"])  # type: ignore[arg-type]
                            for other in qualifying
                        )
                        if not is_minimal:
                            continue
                        tight = (
                            1.0
                            if y_range <= 0.0
                            else float(max(0.0, min(1.0, (iv_y[1] - iv_y[0]) / y_range)))
                        )
                        gain = ref_tight - tight
                        if gain >= tightness_margin:
                            added_rules.append(
                                ChangeRule(
                                    rule_id=f"MCR-{counter:04d}",
                                    lhs_attrs=(x1, x2),
                                    lhs_intervals=(
                                        (float(iv1[0]), float(iv1[1])),
                                        (float(iv2[0]), float(iv2[1])),
                                    ),
                                    rhs_attr=y,
                                    rhs_interval=(float(iv_y[0]), float(iv_y[1])),
                                    support=float(cand["supp"]),
                                    confidence=float(cand["conf"]),
                                    tightness=tight,
                                    rule_type="multi_antecedent_cr",
                                )
                            )
                            gains.append(float(gain))
                            counter += 1

    elapsed = time.perf_counter() - t0
    med_tight = float(np.median([r.tightness for r in added_rules])) if added_rules else 1.0
    med_gain = float(np.median(gains)) if gains else 0.0
    return MultiAntecedentResult(
        added_rules=added_rules,
        pairs_evaluated=pairs_evaluated,
        median_tightness=med_tight,
        median_tightness_gain=med_gain,
        runtime_seconds=elapsed,
    )
