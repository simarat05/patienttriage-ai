"""
Block 10: Multi-Model Evaluation Matrix & Ablation Suite
========================================================
Comprehensive evaluation suite computing:
- Safety metrics: Critical Under-Triage (CUT), ESI-1/2 Sensitivity, Mean Asymmetric Cost
- Standard metrics: Exact Accuracy, Linear/Quadratic Weighted Cohen's Kappa, ROC-AUC
- Operating-point sweeps over under-triage loss weights
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from .ml_models import COST_MATRIX


def triage_metrics(
    y_true_: np.ndarray,
    y_pred: np.ndarray,
    critical_outcome: Optional[np.ndarray] = None,
    latencies: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Compute holistic triage performance and patient safety metrics."""
    y_true_, y_pred = np.asarray(y_true_), np.asarray(y_pred)
    n = len(y_true_)
    exact = float(np.mean(y_true_ == y_pred))
    one_off = float(np.mean(np.abs(y_true_ - y_pred) <= 1))

    # Under-triage: true is MORE acute than predicted (true < pred)
    under_mask = y_true_ < y_pred
    over_mask = y_true_ > y_pred
    under_rate = float(np.mean(under_mask))
    over_rate = float(np.mean(over_mask))

    # Critical under-triage: true ESI 1 or 2 called ESI 3, 4, or 5
    crit_mask = y_true_ <= 2
    cut = float(np.mean(y_pred[crit_mask] >= 3)) if crit_mask.sum() > 0 else 0.0

    # Sensitivity on acute cohort (ESI 1/2)
    acute_sens = float(np.mean(y_pred[crit_mask] <= 2)) if crit_mask.sum() > 0 else 1.0

    # Mean asymmetric cost
    costs = np.array([COST_MATRIX[t - 1, p - 1] for t, p in zip(y_true_, y_pred)])
    mean_cost = float(np.mean(costs))

    kappa = float(cohen_kappa_score(y_true_, y_pred, weights="quadratic"))

    out = {
        "exact_acc": exact,
        "within_1_level": one_off,
        "under_triage_rate": under_rate,
        "over_triage_rate": over_rate,
        "critical_under_triage": cut,
        "acute_sensitivity": acute_sens,
        "mean_asymmetric_cost": mean_cost,
        "quadratic_kappa": kappa,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies is not None and len(latencies) else 0.0,
    }

    if critical_outcome is not None:
        crit = np.asarray(critical_outcome)
        pred_acute = (y_pred <= 2).astype(int)
        if len(np.unique(crit)) > 1:
            try:
                out["outcome_auc"] = float(roc_auc_score(crit, -y_pred))
            except ValueError:
                pass
        out["crit_outcome_recall"] = float(np.mean(pred_acute[crit == 1])) if (crit == 1).sum() > 0 else 1.0

    return out


def evaluate_benchmarks(
    models_dict: Dict[str, np.ndarray],
    y_true: np.ndarray,
    crit_outcomes: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """Format multi-model comparison table."""
    rows = []
    for name, preds in models_dict.items():
        m = triage_metrics(y_true, preds, critical_outcome=crit_outcomes)
        rows.append({
            "Architecture": name,
            "Exact Acc": f"{m['exact_acc']:.1%}",
            "±1 Level": f"{m['within_1_level']:.1%}",
            "Crit. Under-Triage (CUT)": f"{m['critical_under_triage']:.1%}",
            "ESI 1/2 Recall": f"{m['acute_sensitivity']:.1%}",
            "Over-Triage Rate": f"{m['over_triage_rate']:.1%}",
            "Mean Asym. Cost": f"{m['mean_asymmetric_cost']:.2f}",
            "Quadratic Kappa": f"{m['quadratic_kappa']:.3f}",
        })
    return pd.DataFrame(rows).set_index("Architecture")
