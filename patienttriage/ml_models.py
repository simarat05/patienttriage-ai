"""
Block 7: Feature Engineering, Asymmetric Cost Matrix & Model Training
=====================================================================
Transforms patient contexts into model feature vectors, constructs the asymmetric
cost matrix (penalizing under-triage over over-triage), corrects nurse labels using
objective clinical outcomes (ICU transfer, admission), and trains gradient-boosted classifiers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

from .age_bands import (
    AgeBand,
    OVER_TRIAGE_WEIGHT,
    RANDOM_SEED,
    UNDER_TRIAGE_WEIGHT,
)
from .models import PatientContext, parse_payload
from .nlp import ClinicalNLPExtractor
from .rules import predict_resources
from .vitals import score_vitals, shock_index

FEATURE_NAMES: List[str] = [
    "age_years", "age_band", "is_paediatric", "is_geriatric",
    "hr_sev", "rr_sev", "sbp_sev", "spo2_sev", "temp_sev", "gcs_sev", "pain_sev",
    "vitals_aggregate", "worst_channel", "shock_index",
    "n_vitals_present", "completeness", "has_history", "n_prior_visits",
    "n_comorbidities", "immunocompromised", "pregnant",
    "arrival_ambulance", "arrival_walkin",
    "n_red_flags", "n_negated_flags", "min_esi_claim",
    "severity_severe", "severity_mild", "complaint_tokens", "predicted_resources",
    "data_degraded",
]


def build_features(ctx: PatientContext, nlp: Dict[str, Any]) -> Dict[str, float]:
    """Extract numeric feature dictionary from a validated PatientContext."""
    v, band = ctx.vitals, ctx.age_band
    agg, sev = score_vitals(v, band)
    si = shock_index(v)
    return {
        "age_years": ctx.age_years,
        "age_band": float(band),
        "is_paediatric": float(band <= AgeBand.ADOLESCENT),
        "is_geriatric": float(band >= AgeBand.OLDER_ADULT),
        "hr_sev": sev.get("heart_rate", np.nan),
        "rr_sev": sev.get("resp_rate", np.nan),
        "sbp_sev": sev.get("sbp", np.nan),
        "spo2_sev": sev.get("spo2", np.nan),
        "temp_sev": sev.get("temp_c", np.nan),
        "gcs_sev": sev.get("gcs", np.nan),
        "pain_sev": sev.get("pain_score", np.nan),
        "vitals_aggregate": agg,
        "worst_channel": max(sev.values(), default=0.0),
        "shock_index": si if si is not None else np.nan,
        "n_vitals_present": float(len(v.present_core())),
        "completeness": ctx.dq.completeness,
        "has_history": float(ctx.has_history),
        "n_prior_visits": float(len(ctx.prior_visits)),
        "n_comorbidities": float(len(ctx.comorbidities)),
        "immunocompromised": float(ctx.immunocompromised),
        "pregnant": float(ctx.pregnant),
        "arrival_ambulance": float(ctx.arrival_mode in ("ambulance", "transfer")),
        "arrival_walkin": float(ctx.arrival_mode == "walk_in"),
        "n_red_flags": float(len(nlp.get("red_flags", []))),
        "n_negated_flags": float(len(nlp.get("negated_flags", []))),
        "min_esi_claim": float(nlp.get("min_esi_claim", 5)),
        "severity_severe": float(nlp.get("severity_hint") == "severe"),
        "severity_mild": float(nlp.get("severity_hint") == "mild"),
        "complaint_tokens": float(nlp.get("token_count", 0)),
        "predicted_resources": predict_resources(ctx.chief_complaint, ctx, nlp),
        "data_degraded": float(ctx.dq.degraded),
    }


def featurize_frame(
    df: pd.DataFrame,
    extractor: ClinicalNLPExtractor
) -> Tuple[np.ndarray, List[PatientContext]]:
    """Convert dataframe of patient records to feature matrix and context objects."""
    rows, contexts = [], []
    for rec in df.to_dict("records"):
        ctx = parse_payload(rec)
        nlp = extractor.extract(ctx.chief_complaint)
        rows.append(build_features(ctx, nlp))
        contexts.append(ctx)
    return pd.DataFrame(rows)[FEATURE_NAMES].to_numpy(dtype=float), contexts


def build_cost_matrix(
    under_w: float = UNDER_TRIAGE_WEIGHT,
    over_w: float = OVER_TRIAGE_WEIGHT
) -> np.ndarray:
    """Construct asymmetric cost matrix C[true_esi - 1, pred_esi - 1].
    Under-triage cost scales super-linearly with miss magnitude.
    """
    C = np.zeros((5, 5))
    for t in range(5):
        for p in range(5):
            gap = p - t   # >0 means predicted LESS acute than true
            if gap > 0:
                C[t, p] = under_w * (gap ** 1.25) * (1.0 + 0.25 * (4 - t))
            elif gap < 0:
                C[t, p] = over_w * abs(gap)
    return C


COST_MATRIX = build_cost_matrix()


def bayes_decision(proba: np.ndarray, cost: np.ndarray = COST_MATRIX) -> np.ndarray:
    """Select ESI level minimizing expected asymmetric Bayes risk: argmin_p sum_t P(t) C[t, p]."""
    return np.argmin(proba @ cost, axis=1) + 1


def outcome_corrected_label(row: pd.Series) -> int:
    """Correct human nurse triage labels upward based on objective outcomes (e.g. ICU stay)."""
    label = int(row["nurse_esi"])
    if row.get("icu_24h", 0) == 1 or row.get("critical_intervention", 0) == 1:
        label = min(label, 2)
    if row.get("icu_24h", 0) == 1 and row.get("critical_intervention", 0) == 1:
        label = min(label, 1 if row.get("true_esi", 5) == 1 else 2)
    if row.get("admitted", 0) == 1:
        label = min(label, 3)
    return int(label)


def fit_model(X_: np.ndarray, y_: np.ndarray, acuity_weighting: bool = True):
    """Fit a gradient-boosted multi-class ESI classifier with sample weighting."""
    w = None
    if acuity_weighting:
        w = np.array([{1: 12.0, 2: 4.0, 3: 1.0, 4: 1.0, 5: 1.5}[int(v)] for v in y_])
    if _HAS_XGB:
        m = XGBClassifier(
            n_estimators=350, max_depth=5, learning_rate=0.07, subsample=0.85,
            colsample_bytree=0.85, reg_lambda=1.5, min_child_weight=3,
            random_state=RANDOM_SEED, eval_metric="mlogloss"
        )
        # Shift 1-indexed ESI levels to 0-indexed for XGBoost
        m.fit(X_, y_ - 1, sample_weight=w)
        return m
    else:
        m = HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.07,
            l2_regularization=1.5, random_state=RANDOM_SEED
        )
        m.fit(X_, y_, sample_weight=w)
        return m
