"""Wrapper around vendored CR-Miner for discovering Change Rules (CRs)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VENDOR_SRC = Path(__file__).resolve().parent.parent / "vendor" / "Change_Rules" / "src"


def _load_vendor_module(module_name: str, filename: str) -> Any:
    path = VENDOR_SRC / filename
    if not path.exists():
        raise FileNotFoundError(f"Vendored CR-Miner file not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load vendored module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_diff_mod = _load_vendor_module("_cr_miner_diff_function", "diffFunction.py")
_cr_mod = _load_vendor_module("_cr_miner_discovery", "changerulesdiscovery.py")

VendorDifferentialFunction = _diff_mod.DifferentialFunction
VendorChangeRuleDiscovery = _cr_mod.ChangeRuleDiscovery


@dataclass(frozen=True)
class ChangeRule:
    """A mined Change Rule over consecutive deltas with optional condition."""

    rule_id: str
    lhs_attrs: tuple[str, ...]
    lhs_intervals: tuple[tuple[float, float], ...]
    rhs_attr: str
    rhs_interval: tuple[float, float]
    support: float
    confidence: float
    tightness: float
    condition: str | None = None
    rule_type: str = "cr"

    def format_rule(self) -> str:
        """Render a concise human-readable representation of the rule."""
        lhs = " AND ".join(
            f"{attr} [{lo:.4g}, {hi:.4g}]"
            for attr, (lo, hi) in zip(self.lhs_attrs, self.lhs_intervals)
        )
        rhs = f"{self.rhs_attr} [{self.rhs_interval[0]:.4g}, {self.rhs_interval[1]:.4g}]"
        prefix = f"[{self.condition}] " if self.condition else ""
        return f"{prefix}{lhs} -> {rhs}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["lhs_attrs"] = list(self.lhs_attrs)
        data["lhs_intervals"] = [list(iv) for iv in self.lhs_intervals]
        data["rhs_interval"] = list(self.rhs_interval)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChangeRule:
        return cls(
            rule_id=str(data["rule_id"]),
            lhs_attrs=tuple(data["lhs_attrs"]),
            lhs_intervals=tuple((float(lo), float(hi)) for lo, hi in data["lhs_intervals"]),
            rhs_attr=str(data["rhs_attr"]),
            rhs_interval=(float(data["rhs_interval"][0]), float(data["rhs_interval"][1])),
            support=float(data["support"]),
            confidence=float(data["confidence"]),
            tightness=float(data["tightness"]),
            condition=data.get("condition"),
            rule_type=str(data.get("rule_type", "cr")),
        )


@dataclass
class MiningResult:
    """Output of CR mining including differential functions and tightness summary."""

    rules: list[ChangeRule]
    psi: dict[str, list[dict[str, Any]]]
    bitsets: dict[str, dict[tuple[float, float], np.ndarray]]
    theta: float
    chi: float
    runtime_seconds: float
    median_tightness: float
    pct_wide_rules: float
    rhs_ranges: dict[str, float]


def compute_delta_ranges(delta_df: pd.DataFrame, sensor_cols: list[str]) -> dict[str, float]:
    """Compute full delta range ``nanmax - nanmin`` for each sensor column."""
    ranges: dict[str, float] = {}
    for col in sensor_cols:
        dcol = f"delta_{col}"
        if dcol not in delta_df.columns:
            continue
        vals = delta_df[dcol].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size < 2:
            ranges[col] = 0.0
        else:
            ranges[col] = float(np.max(finite) - np.min(finite))
    return ranges


def _compute_tightness(interval: tuple[float, float], rhs_range: float) -> float:
    if rhs_range <= 0.0:
        return 1.0
    width = float(interval[1]) - float(interval[0])
    return float(max(0.0, min(1.0, width / rhs_range)))


def _discover_col_nan_safe(
    values: np.ndarray,
    dcol: str,
    theta: float,
    helper: Any,
) -> tuple[list[dict[str, Any]], dict[tuple[float, float], np.ndarray]]:
    """NaN-safe equivalent of CR-Miner's DifferentialFunction.discover for one column.

    Missing deltas evaluate to ``False`` in every interval bitset (never interpolated),
    and ``longest_consecutive_segment`` is delegated to the vendored CR-Miner class.
    """
    m = len(values)
    tau = math.ceil(theta * m)
    finite_mask = np.isfinite(values)
    finite_vals = values[finite_mask]
    unique_sorted = np.sort(np.unique(finite_vals))
    if unique_sorted.size < 2 or int(finite_mask.sum()) < tau:
        return [], {}

    min_spacing = float(np.std(finite_vals)) / 10.0
    if min_spacing > 0.0:
        keep_mask = np.concatenate(([True], np.diff(unique_sorted) > min_spacing))
        unique_vals = unique_sorted[keep_mask]
    else:
        unique_vals = unique_sorted
    if unique_vals[-1] != unique_sorted[-1]:
        unique_vals = np.append(unique_vals, unique_sorted[-1])

    psi_a: list[dict[str, Any]] = []
    bitsets_a: dict[tuple[float, float], np.ndarray] = {}
    minimal_lower_bounds: set[float] = set()

    current_level: list[dict[str, Any]] = []
    for i in range(len(unique_vals) - 1):
        lo, hi = float(unique_vals[i]), float(unique_vals[i + 1])
        interval = (lo, hi)
        bitset = finite_mask & (values >= lo) & (values <= hi)
        max_run, start_idx = helper.longest_consecutive_segment(bitset, tau)
        if max_run >= tau and lo not in minimal_lower_bounds:
            psi_a.append(
                {
                    "attribute": dcol,
                    "interval": interval,
                    "support": max_run / m,
                    "max_seg": max_run,
                    "start_idx": start_idx,
                }
            )
            bitsets_a[interval] = bitset
            minimal_lower_bounds.add(lo)
        current_level.append({"l": lo, "u": hi, "bitset": bitset})

    while len(current_level) > 1:
        next_level: list[dict[str, Any]] = []
        for i in range(len(current_level) - 1):
            left = current_level[i]
            right = current_level[i + 1]
            lo, hi = left["l"], right["u"]
            if lo in minimal_lower_bounds:
                continue
            interval = (lo, hi)
            new_bitset = left["bitset"] | right["bitset"]
            max_run, start_idx = helper.longest_consecutive_segment(new_bitset, tau)
            if max_run >= tau and lo not in minimal_lower_bounds:
                psi_a.append(
                    {
                        "attribute": dcol,
                        "interval": interval,
                        "support": max_run / m,
                        "max_seg": max_run,
                        "start_idx": start_idx,
                    }
                )
                bitsets_a[interval] = new_bitset
                minimal_lower_bounds.add(lo)
            next_level.append({"l": lo, "u": hi, "bitset": new_bitset})
        current_level = next_level

    return psi_a, bitsets_a


def discover_differential_functions(
    delta_df: pd.DataFrame,
    sensor_cols: list[str],
    theta: float,
    verbose: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[tuple[float, float], np.ndarray]]]:
    """Discover CR-Miner differential functions per delta column.

    Columns with zero missing values delegate directly to vendored
    ``DifferentialFunction.discover``. Columns containing NaNs use ``_discover_col_nan_safe``
    so NaNs are never interpolated and ``np.std`` does not collapse interval pruning.
    """
    psi: dict[str, list[dict[str, Any]]] = {}
    bitsets: dict[str, dict[tuple[float, float], np.ndarray]] = {}
    if len(delta_df) == 0:
        return {f"delta_{c}": [] for c in sensor_cols}, {f"delta_{c}": {} for c in sensor_cols}

    clean_cols: list[str] = []
    nan_cols: list[str] = []
    for col in sensor_cols:
        dcol = f"delta_{col}"
        vals = delta_df[dcol].to_numpy(dtype=float)
        if np.all(np.isfinite(vals)):
            clean_cols.append(dcol)
        else:
            nan_cols.append(dcol)

    ctx = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with ctx:
        if clean_cols:
            vendor_df = VendorDifferentialFunction(delta_df[clean_cols].reset_index(drop=True))
            clean_psi, clean_bitsets = vendor_df.discover(
                theta=theta, priority_col=None, stop_if_missing=False
            )
            psi.update(clean_psi)
            bitsets.update(clean_bitsets)
        if nan_cols:
            helper = VendorDifferentialFunction(delta_df[[nan_cols[0]]].reset_index(drop=True))
            for dcol in nan_cols:
                vals = delta_df[dcol].to_numpy(dtype=float)
                psi_a, bitsets_a = _discover_col_nan_safe(vals, dcol, theta, helper)
                psi[dcol] = psi_a
                bitsets[dcol] = bitsets_a

    # Keep consistent column order.
    ordered_psi = {f"delta_{c}": psi.get(f"delta_{c}", []) for c in sensor_cols}
    ordered_bitsets = {f"delta_{c}": bitsets.get(f"delta_{c}", {}) for c in sensor_cols}
    return ordered_psi, ordered_bitsets


def _strip_delta_prefix(col: str) -> str:
    return col[6:] if col.startswith("delta_") else col


def mine_change_rules(
    delta_df: pd.DataFrame,
    sensor_cols: list[str],
    theta: float = 0.4,
    chi: float = 0.7,
    rhs_ranges: dict[str, float] | None = None,
    condition: str | None = None,
    rule_prefix: str = "CR",
    verbose: bool = False,
) -> MiningResult:
    """Mine single-antecedent Change Rules on time-ordered ``delta_df``."""
    t0 = time.perf_counter()
    ranges = rhs_ranges if rhs_ranges is not None else compute_delta_ranges(delta_df, sensor_cols)
    psi, bitsets = discover_differential_functions(
        delta_df, sensor_cols, theta=theta, verbose=verbose
    )

    rules: list[ChangeRule] = []
    if len(delta_df) > 0:
        discovery = VendorChangeRuleDiscovery(psi, bitsets)
        counter = 1
        for col in sensor_cols:
            lhs_dcol = f"delta_{col}"
            if not psi.get(lhs_dcol):
                continue
            raw_rules = discovery.discover_rules(lhs_attr=lhs_dcol, chi=chi)
            for rr in raw_rules:
                rhs_attr = _strip_delta_prefix(rr["rhs_attr"])
                rhs_iv = (float(rr["rhs_interval"][0]), float(rr["rhs_interval"][1]))
                lhs_iv = (float(rr["lhs_interval"][0]), float(rr["lhs_interval"][1]))
                tight = _compute_tightness(rhs_iv, ranges.get(rhs_attr, 0.0))
                rules.append(
                    ChangeRule(
                        rule_id=f"{rule_prefix}-{counter:04d}",
                        lhs_attrs=(col,),
                        lhs_intervals=(lhs_iv,),
                        rhs_attr=rhs_attr,
                        rhs_interval=rhs_iv,
                        support=float(rr["support_global"]),
                        confidence=float(rr["confidence"]),
                        tightness=tight,
                        condition=condition,
                        rule_type="conditional_cr" if condition else "cr",
                    )
                )
                counter += 1

    elapsed = time.perf_counter() - t0
    if rules:
        tight_vals = np.array([r.tightness for r in rules], dtype=float)
        median_tight = float(np.median(tight_vals))
        pct_wide = float(100.0 * np.mean(tight_vals > 0.9))
    else:
        median_tight = 1.0
        pct_wide = 0.0

    return MiningResult(
        rules=rules,
        psi=psi,
        bitsets=bitsets,
        theta=theta,
        chi=chi,
        runtime_seconds=elapsed,
        median_tightness=median_tight,
        pct_wide_rules=pct_wide,
        rhs_ranges=ranges,
    )


def reproduce_paper_patients(
    patients_csv: str | Path = "vendor/Change_Rules/datasets/patients.csv",
    theta: float = 0.6,
    chi: float = 0.7,
    max_rows: int = 2000,
) -> dict[str, Any]:
    """Reproduce CR-Miner in its native attribute-ordered mode on the authors' patients.csv."""
    path = Path(patients_csv)
    if not path.exists():
        raise FileNotFoundError(f"Authors' dataset not found at {path}")

    df = pd.read_csv(path).dropna()
    if max_rows and len(df) > max_rows:
        df = df.iloc[:max_rows].copy()
    cols = list(df.columns)

    t0 = time.perf_counter()
    all_rules: list[ChangeRule] = []
    counter = 1
    for order_col in cols:
        ordered = df.sort_values(by=order_col, kind="mergesort").reset_index(drop=True)
        delta_df = ordered[cols].diff().iloc[1:].reset_index(drop=True)
        delta_df.columns = [f"delta_{c}" for c in cols]
        ranges = compute_delta_ranges(delta_df, cols)
        psi, bitsets = discover_differential_functions(delta_df, cols, theta=theta, verbose=False)
        lhs_dcol = f"delta_{order_col}"
        if not psi.get(lhs_dcol):
            continue
        discovery = VendorChangeRuleDiscovery(psi, bitsets)
        for rr in discovery.discover_rules(lhs_attr=lhs_dcol, chi=chi):
            rhs_attr = _strip_delta_prefix(rr["rhs_attr"])
            rhs_iv = (float(rr["rhs_interval"][0]), float(rr["rhs_interval"][1]))
            lhs_iv = (float(rr["lhs_interval"][0]), float(rr["lhs_interval"][1]))
            all_rules.append(
                ChangeRule(
                    rule_id=f"PAT-{counter:04d}",
                    lhs_attrs=(order_col,),
                    lhs_intervals=(lhs_iv,),
                    rhs_attr=rhs_attr,
                    rhs_interval=rhs_iv,
                    support=float(rr["support_global"]),
                    confidence=float(rr["confidence"]),
                    tightness=_compute_tightness(rhs_iv, ranges.get(rhs_attr, 0.0)),
                )
            )
            counter += 1
    elapsed = time.perf_counter() - t0
    median_tight = float(np.median([r.tightness for r in all_rules])) if all_rules else 1.0
    return {
        "rows_used": int(len(df)),
        "columns": cols,
        "theta": theta,
        "chi": chi,
        "rule_count": len(all_rules),
        "median_tightness": median_tight,
        "runtime_seconds": elapsed,
        "rules": all_rules,
    }
