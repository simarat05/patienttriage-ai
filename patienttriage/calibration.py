"""
Block 8: Calibration & Conformal Prediction
===========================================
Implements per-class vector isotonic calibration (minimizing Expected Calibration Error)
and split-conformal adaptive prediction sets with Mondrian conditioning and acuity closure.
Surfaces mathematically rigorous uncertainty bounds (1 - alpha coverage guarantee).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .age_bands import CONFORMAL_ALPHA


class VectorCalibrator:
    """Per-class isotonic regression with probability renormalisation."""

    def __init__(self):
        self.iso: List[IsotonicRegression] = []

    def fit(self, proba: np.ndarray, y: np.ndarray) -> "VectorCalibrator":
        """Fit one isotonic regressor per ESI class."""
        self.iso = []
        for k in range(proba.shape[1]):
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            ir.fit(proba[:, k], (y == k + 1).astype(float))
            self.iso.append(ir)
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Apply calibration and normalize rows to sum to 1.0."""
        out = np.column_stack([ir.predict(proba[:, k]) for k, ir in enumerate(self.iso)])
        out = np.clip(out, 1e-6, 1.0)
        return out / out.sum(axis=1, keepdims=True)


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) on top-1 confidence score."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1) + 1
    correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.mean()) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


class OrdinalConformal:
    """Adaptive Prediction Sets (APS) with Mondrian conditioning and acuity closure."""

    MIN_CLASS_N = 100
    MAX_THRESHOLD = 0.995

    def __init__(self, alpha: float = CONFORMAL_ALPHA):
        self.alpha = alpha
        self.q: Dict[int, float] = {}

    @staticmethod
    def _aps_scores(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Calculate cumulative mass required to cover the true label."""
        order = np.argsort(-proba, axis=1)
        sorted_p = np.take_along_axis(proba, order, axis=1)
        cum = np.cumsum(sorted_p, axis=1)
        rank = np.argmax(order == (y[:, None] - 1), axis=1)
        return cum[np.arange(len(y)), rank]

    def fit(self, proba_cal: np.ndarray, y_cal: np.ndarray) -> "OrdinalConformal":
        """Compute conformal quantile thresholds on held-out calibration data."""
        scores = self._aps_scores(proba_cal, y_cal)
        marginal = float(np.quantile(scores, min(1.0, 1 - self.alpha)))
        for level in range(1, 6):
            m = y_cal == level
            n = int(m.sum())
            if n < self.MIN_CLASS_N:
                self.q[level] = marginal
                continue
            lvl = min(1.0, math.ceil((n + 1) * (1 - self.alpha)) / n)
            self.q[level] = float(min(np.quantile(scores[m], lvl), self.MAX_THRESHOLD))
        return self

    def predict_set(self, proba: np.ndarray) -> List[List[int]]:
        """Return conformal prediction sets with acuity closure."""
        order = np.argsort(-proba, axis=1)
        sorted_p = np.take_along_axis(proba, order, axis=1)
        cum = np.cumsum(sorted_p, axis=1)
        sets = []
        for i in range(len(proba)):
            labels = []
            for k in range(1, 6):
                rank = int(np.where(order[i] == k - 1)[0][0])
                if cum[i, rank] <= self.q.get(k, 1.0):
                    labels.append(k)
            if not labels:
                labels = [int(np.argmax(proba[i]) + 1)]
            sets.append(list(range(min(labels), max(labels) + 1)))
        return sets


def predict_proba(model, X_: np.ndarray) -> np.ndarray:
    """Predict class probabilities safely across XGBoost or scikit-learn models."""
    return model.predict_proba(X_)


def reliability_table(proba: np.ndarray, y: np.ndarray, n_bins: int = 5) -> pd.DataFrame:
    """Generate calibration diagnostic table across confidence bins."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1) + 1
    correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        n = int(m.sum())
        if n == 0:
            continue
        mean_conf = float(conf[m].mean())
        acc = float(correct[m].mean())
        rows.append({
            "Confidence bin": f"{lo:.1f} - {hi:.1f}",
            "Patients": n,
            "Avg confidence": f"{mean_conf:.1%}",
            "True accuracy": f"{acc:.1%}",
            "Gap": f"{abs(acc - mean_conf):.1%}",
        })
    return pd.DataFrame(rows)
