"""Context factor beta wrapper around vendored CR-Miner's ContextBeta (RandomForest)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VENDOR_SRC = Path(__file__).resolve().parent.parent / "vendor" / "Change_Rules" / "src"


def _load_vendor_context() -> Any:
    path = VENDOR_SRC / "context_beta.py"
    if not path.exists():
        raise FileNotFoundError(f"Vendored context_beta.py not found: {path}")
    spec = importlib.util.spec_from_file_location("_cr_miner_context_beta", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load vendored context_beta.py from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ctx_mod = _load_vendor_context()
VendorContextBeta = _ctx_mod.ContextBeta


@dataclass
class ContextScores:
    """Computed beta values, bounded down-weighting factors, and top context attributes."""

    beta: dict[str, np.ndarray]
    weights: dict[str, np.ndarray]
    context_attrs: dict[str, list[str]]
    z_scores: dict[str, np.ndarray]


def _select_relevant_attrs(
    weights_map: dict[str, float],
    max_context_attrs: int = 5,
) -> list[str]:
    """Select R_t using the paper's largest-drop gap rule (Section 4), capped for clarity."""
    positive = [(col, float(w)) for col, w in weights_map.items() if float(w) > 0.0]
    if not positive:
        return []
    positive.sort(key=lambda kv: (-kv[1], kv[0]))
    if len(positive) == 1:
        return [positive[0][0]]
    drops = [positive[i][1] - positive[i + 1][1] for i in range(len(positive) - 1)]
    c_star = int(np.argmax(drops))
    take = max(1, min(c_star + 1, max_context_attrs))
    return [col for col, _ in positive[:take]]


class ContextBetaModel:
    """Fit per-sensor RandomForest context weights strictly on training deltas."""

    def __init__(
        self,
        sensor_cols: list[str],
        window_size: int = 4,
        max_context_attrs: int = 5,
        threshold: float = 1.5,
        lambda_factor: float = 1.5,
    ) -> None:
        self.sensor_cols = list(sensor_cols)
        self.window_size = int(window_size)
        self.max_context_attrs = int(max_context_attrs)
        self.threshold = float(threshold)
        self.lambda_factor = float(lambda_factor)
        self.attr_weights: dict[str, dict[str, float]] = {}
        self.relevant_attrs: dict[str, list[str]] = {}
        self._delta_cols = [f"delta_{c}" for c in self.sensor_cols]

    def fit(self, train_deltas: pd.DataFrame) -> ContextBetaModel:
        """Learn RandomForest feature-importance weights for each sensor on ``train_deltas``."""
        delta_only = train_deltas[self._delta_cols].reset_index(drop=True).copy()
        self.attr_weights = {}
        self.relevant_attrs = {}

        if len(delta_only) <= self.window_size + 2 or len(self._delta_cols) < 2:
            for col in self.sensor_cols:
                self.attr_weights[col] = {}
                self.relevant_attrs[col] = []
            return self

        with contextlib.redirect_stdout(io.StringIO()):
            first_ctx = VendorContextBeta(
                delta_only, self.sensor_cols[0], window_size=self.window_size
            )
            z_df = first_ctx.compute_z_scores()
            # Symmetric magnitude avoids ignoring large negative process jumps.
            z_abs = z_df.abs()

            for col in self.sensor_cols:
                ctx = VendorContextBeta(delta_only, col, window_size=self.window_size)
                labels = ctx.generate_labels(
                    z_abs,
                    target_flag="",
                    threshold=self.threshold,
                    lambda_factor=self.lambda_factor,
                )
                w_map = ctx.train_context_model(z_df, labels)
                rel = _select_relevant_attrs(w_map, max_context_attrs=self.max_context_attrs)
                self.attr_weights[col] = {k: float(v) for k, v in w_map.items()}
                self.relevant_attrs[col] = rel

        return self

    def score(
        self,
        deltas: pd.DataFrame,
        history_deltas: pd.DataFrame | None = None,
    ) -> ContextScores:
        """Compute causal ``beta`` values and down-weighting factors on ``deltas``."""
        n = len(deltas)
        delta_cur = deltas[self._delta_cols].reset_index(drop=True).copy()

        if history_deltas is not None and len(history_deltas) > 0:
            hist = history_deltas[self._delta_cols].tail(self.window_size).reset_index(drop=True)
            offset = len(hist)
            combined = pd.concat([hist, delta_cur], ignore_index=True)
        else:
            offset = 0
            combined = delta_cur

        with contextlib.redirect_stdout(io.StringIO()):
            ctx = VendorContextBeta(combined, self.sensor_cols[0], window_size=self.window_size)
            z_full = ctx.compute_z_scores()

        z_cur = z_full.iloc[offset:].reset_index(drop=True)
        z_filled = z_cur.fillna(0.0)

        beta_map: dict[str, np.ndarray] = {}
        weight_map: dict[str, np.ndarray] = {}
        ctx_attrs_map: dict[str, list[str]] = {}
        z_map: dict[str, np.ndarray] = {}

        for col in self.sensor_cols:
            dcol = f"delta_{col}"
            z_target = z_cur[dcol].to_numpy(dtype=float)
            z_map[col] = z_target

            rel_dcols = self.relevant_attrs.get(col, [])
            w_dict = self.attr_weights.get(col, {})
            if rel_dcols:
                w_vec = np.array([w_dict.get(rc, 0.0) for rc in rel_dcols], dtype=float)
                weighted_ctx = z_filled[rel_dcols].to_numpy(dtype=float) @ w_vec
                ctx_names = [rc[6:] if rc.startswith("delta_") else rc for rc in rel_dcols]
            else:
                weighted_ctx = np.zeros(n, dtype=float)
                ctx_names = []

            beta_arr = np.where(np.isfinite(z_target), z_target - weighted_ctx, np.nan)
            beta_map[col] = beta_arr
            ctx_attrs_map[col] = ctx_names

            # Down-weight when related context attributes explain part of |z_target|.
            cw = np.ones(n, dtype=float)
            valid = np.isfinite(z_target) & (np.abs(z_target) > 1e-6)
            cw[valid] = np.clip(
                np.abs(beta_arr[valid]) / (np.abs(z_target[valid]) + 1e-6),
                0.0,
                1.0,
            )
            weight_map[col] = cw

        return ContextScores(
            beta=beta_map,
            weights=weight_map,
            context_attrs=ctx_attrs_map,
            z_scores=z_map,
        )
