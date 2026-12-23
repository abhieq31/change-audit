"""Baseline anomaly detectors on consecutive deltas: robust z-score (MAD) and IsolationForest."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class MadZScoreBaseline:
    """Per-sensor robust z-score (MAD) baseline fit strictly on training deltas."""

    def __init__(self, sensor_cols: list[str], quantile: float = 0.95) -> None:
        self.sensor_cols = list(sensor_cols)
        self.quantile = float(quantile)
        self._delta_cols = [f"delta_{c}" for c in self.sensor_cols]
        self.medians: np.ndarray = np.zeros(len(sensor_cols), dtype=float)
        self.scales: np.ndarray = np.ones(len(sensor_cols), dtype=float)
        self.threshold: float = 1e-9

    def fit(self, train_deltas: pd.DataFrame) -> MadZScoreBaseline:
        """Fit per-sensor median, scaled MAD (fallback std), and train q95 threshold."""
        arr = train_deltas[self._delta_cols].to_numpy(dtype=float)
        meds = np.zeros(len(self.sensor_cols), dtype=float)
        scales = np.ones(len(self.sensor_cols), dtype=float)

        for j in range(arr.shape[1]):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                meds[j] = 0.0
                scales[j] = 0.0
                continue
            med = float(np.median(finite))
            mad = float(1.4826 * np.median(np.abs(finite - med)))
            if mad <= 1e-12:
                std = float(np.std(finite))
                mad = std if std > 1e-12 else 0.0
            meds[j] = med
            scales[j] = mad

        self.medians = meds
        self.scales = scales
        train_scores, _ = self.score(train_deltas)
        self.threshold = max(float(np.quantile(train_scores, self.quantile)), 1e-9)
        return self

    def score(self, delta_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        """Return ``(max_abs_robust_z, worst_sensor)`` per transition, ignoring NaNs."""
        if len(delta_df) == 0:
            return np.zeros(0, dtype=float), []
        arr = delta_df[self._delta_cols].to_numpy(dtype=float)
        n, p = arr.shape
        z = np.full((n, p), -np.inf, dtype=float)
        for j in range(p):
            if self.scales[j] <= 0.0:
                continue
            valid = np.isfinite(arr[:, j])
            z[valid, j] = np.abs(arr[valid, j] - self.medians[j]) / self.scales[j]

        has_any = np.any(np.isfinite(z), axis=1)
        scores = np.zeros(n, dtype=float)
        worst_sensors: list[str] = [""] * n
        for i in range(n):
            if has_any[i]:
                idx = int(np.argmax(z[i]))
                scores[i] = float(z[i, idx])
                worst_sensors[i] = self.sensor_cols[idx]
        return scores, worst_sensors

    def predict(self, delta_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return ``(flagged_bool, scores, worst_sensors)`` using train-calibrated threshold."""
        scores, worst = self.score(delta_df)
        return scores >= self.threshold, scores, worst


class IsolationForestBaseline:
    """IsolationForest baseline fit strictly on training deltas (train-median imputed)."""

    def __init__(
        self,
        sensor_cols: list[str],
        n_estimators: int = 200,
        quantile: float = 0.95,
        random_state: int = 42,
    ) -> None:
        self.sensor_cols = list(sensor_cols)
        self.n_estimators = int(n_estimators)
        self.quantile = float(quantile)
        self.random_state = int(random_state)
        self._delta_cols = [f"delta_{c}" for c in self.sensor_cols]
        self.fill_medians: np.ndarray = np.zeros(len(sensor_cols), dtype=float)
        self.model: IsolationForest | None = None
        self.threshold: float = 1e-9

    def _prepare(self, delta_df: pd.DataFrame) -> np.ndarray:
        arr = delta_df[self._delta_cols].to_numpy(dtype=float).copy()
        for j in range(arr.shape[1]):
            bad = ~np.isfinite(arr[:, j])
            if bad.any():
                arr[bad, j] = self.fill_medians[j]
        return arr

    def fit(self, train_deltas: pd.DataFrame) -> IsolationForestBaseline:
        """Fit IsolationForest and train q95 anomaly score threshold on ``train_deltas``."""
        raw = train_deltas[self._delta_cols].to_numpy(dtype=float)
        meds = np.zeros(raw.shape[1], dtype=float)
        for j in range(raw.shape[1]):
            finite = raw[:, j][np.isfinite(raw[:, j])]
            meds[j] = float(np.median(finite)) if finite.size > 0 else 0.0
        self.fill_medians = meds

        x_train = self._prepare(train_deltas)
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        self.model.fit(x_train)
        train_scores = self.score(train_deltas)
        self.threshold = max(float(np.quantile(train_scores, self.quantile)), 1e-9)
        return self

    def score(self, delta_df: pd.DataFrame) -> np.ndarray:
        """Return higher-is-more-anomalous scores (``-score_samples``)."""
        if self.model is None:
            raise RuntimeError("IsolationForestBaseline must be fit before calling score().")
        if len(delta_df) == 0:
            return np.zeros(0, dtype=float)
        x = self._prepare(delta_df)
        return -self.model.score_samples(x)

    def predict(self, delta_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(flagged_bool, scores)`` using train-calibrated threshold."""
        scores = self.score(delta_df)
        return scores >= self.threshold, scores
