"""
Block 9: End-to-End Triage Inference Engine & Decision Router
=============================================================
Orchestrates the entire intake-to-recommendation pipeline:
1. Parse & fail-degraded validation
2. Age-banded physiological acuity calculation
3. Clinical NLP extraction
4. Contradiction detection
5. Deterministic safety floor rule evaluation
6. Machine-learned Bayesian risk classification under asymmetric costs
7. Probability vector calibration & conformal prediction set estimation
8. Safe decision routing & human explainability synthesis
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .age_bands import (
    ACUTE_MASS_THRESHOLD,
    CONFIDENCE_ESCALATION_THRESHOLD,
    ESCALATION_FLOOR,
    MIN_VITALS_FOR_LOW_ACUITY,
    ESILevel,
)
from .calibration import OrdinalConformal, VectorCalibrator, predict_proba
from .ml_models import COST_MATRIX, FEATURE_NAMES, bayes_decision, build_features
from .models import PatientContext, TriageResult, parse_payload
from .nlp import ClinicalNLPExtractor
from .rules import detect_contradiction, rule_layer
from .vitals import score_vitals


class TriageInferenceEngine:
    """Production triage assessment inference engine.
    Stateless per call and safe for concurrent API requests.
    """

    def __init__(
        self,
        model=None,
        calibrator: Optional[VectorCalibrator] = None,
        conformal: Optional[OrdinalConformal] = None,
        extractor: Optional[ClinicalNLPExtractor] = None,
        cost_matrix: np.ndarray = COST_MATRIX,
        confidence_threshold: float = CONFIDENCE_ESCALATION_THRESHOLD,
    ):
        self.model = model
        self.calibrator = calibrator
        self.conformal = conformal
        self.extractor = extractor or ClinicalNLPExtractor()
        self.cost_matrix = cost_matrix
        self.confidence_threshold = confidence_threshold

    def _learned(self, features: Dict[str, float]) -> Tuple[ESILevel, np.ndarray, List[int]]:
        """Evaluate ML layer, calibrate probabilities, and construct conformal prediction set."""
        if self.model is None:
            # Fallback when no ML model is trained yet
            return ESILevel.ESI_3, np.array([0.02, 0.18, 0.55, 0.20, 0.05]), [1, 2, 3, 4, 5]

        row = np.array([[features[k] for k in FEATURE_NAMES]], dtype=float)
        raw_p = predict_proba(self.model, row)
        proba = self.calibrator.transform(raw_p)[0] if self.calibrator else raw_p[0]
        cset = self.conformal.predict_set(proba[None, :])[0] if self.conformal else [1, 2, 3, 4, 5]
        level = ESILevel(int(bayes_decision(proba[None, :], self.cost_matrix)[0]))
        return level, proba, cset

    @staticmethod
    def _confidence(
        proba: np.ndarray,
        cset: List[int],
        rule_esi: ESILevel,
        learned_esi: ESILevel,
        ctx: PatientContext,
        contradiction: bool
    ) -> float:
        """Compute holistic calibrated confidence score (0.0 to 1.0)."""
        top1 = float(np.max(proba))
        set_penalty = 1.0 - 0.15 * (len(cset) - 1)
        agreement = 1.0 if rule_esi == learned_esi else max(0.0, 1.0 - 0.22 * abs(int(rule_esi) - int(learned_esi)))
        conf = 0.40 * top1 + 0.25 * max(0.0, set_penalty) + 0.35 * agreement
        conf *= (0.75 + 0.25 * ctx.dq.completeness)
        if not ctx.has_history:
            conf *= 0.93
        if contradiction:
            conf *= 0.65
        if ctx.dq.dropped_channels:
            conf *= 0.90
        if ctx.dq.stale_vitals_minutes and ctx.dq.stale_vitals_minutes > 60:
            conf *= 0.85
        return float(min(1.0, max(0.0, conf)))

    def _route(
        self,
        base_esi: ESILevel,
        confidence: float,
        cset: List[int],
        proba: np.ndarray,
        contradiction: bool,
        ctx: PatientContext
    ) -> Tuple[ESILevel, bool, Optional[str]]:
        """Determine final ESI level and check for safe uncertainty escalation."""
        reasons: List[str] = []
        base = int(base_esi)

        acute_mass = float(proba[0] + proba[1]) if len(proba) >= 2 else 0.0
        if base >= 3 and acute_mass >= ACUTE_MASS_THRESHOLD:
            reasons.append(f"P(ESI 1-2) = {acute_mass:.2f} >= {ACUTE_MASS_THRESHOLD:.2f}")
        if contradiction:
            reasons.append("narrative/vitals contradiction")
        if confidence < self.confidence_threshold:
            reasons.append(f"confidence {confidence:.2f} < {self.confidence_threshold:.2f}")

        target = base - 1 if reasons else base

        if len(ctx.vitals.present_core()) < MIN_VITALS_FOR_LOW_ACUITY and target >= 4:
            target = 3
            reasons.append("insufficient observations to assign low acuity")

        # Invariants:
        # 1. Never downgrade acuity (target <= base)
        # 2. Uncertainty escalates by 1 level to floor of ESI-2 (never automatically to ESI-1)
        if target < base:
            target = max(target, int(ESCALATION_FLOOR))
        target = min(target, base)

        final = ESILevel(int(np.clip(target, 1, 5)))
        escalated = int(final) < base
        return final, escalated, "; ".join(reasons) if reasons else None

    @staticmethod
    def _contributions(
        features: Dict[str, float],
        sev: Dict[str, float],
        nlp: Dict[str, Any],
        trace: Dict[str, str]
    ) -> Dict[str, float]:
        """Generate human-interpretable feature contribution drivers."""
        contrib = {f"vital:{k}": round(v, 3) for k, v in sev.items() if v > 0.05}
        for flag in nlp.get("red_flags", []):
            contrib[f"redflag:{flag}"] = 1.0
        for rule, _ in trace.items():
            contrib[f"rule:{rule}"] = 1.0
        if features.get("completeness", 1.0) < 1.0:
            contrib["data:incomplete_observations"] = round(1 - features["completeness"], 2)
        return dict(sorted(contrib.items(), key=lambda kv: -kv[1])[:8])

    def score(self, payload: Dict[str, Any]) -> TriageResult:
        """Process one patient arrival encounter and return complete TriageResult."""
        t0 = time.perf_counter()
        ctx = parse_payload(payload)
        agg, sev = score_vitals(ctx.vitals, ctx.age_band)
        nlp = self.extractor.extract(ctx.chief_complaint)
        contradiction, contra_why = detect_contradiction(nlp, agg, sev)
        rule_esi, trace = rule_layer(ctx, agg, sev, nlp, contradiction)
        features = build_features(ctx, nlp)
        learned_esi, proba, cset = self._learned(features)

        # Structural safety floor: more acute level between rules and model wins
        base_esi = ESILevel(min(int(rule_esi), int(learned_esi)))
        confidence = self._confidence(proba, cset, rule_esi, learned_esi, ctx, contradiction)
        final_esi, escalated, reason = self._route(base_esi, confidence, cset, proba, contradiction, ctx)

        if self.conformal is None:
            cset = [int(final_esi)]

        parts = [
            f"Rule layer: ESI-{int(rule_esi)}",
            f"model: ESI-{int(learned_esi)}",
            f"combined: ESI-{int(final_esi)}",
        ]
        if trace:
            parts.append("triggered: " + ", ".join(f"{k}({v})" for k, v in trace.items()))
        if contradiction:
            parts.append(f"CONTRADICTION: {contra_why}")
        if ctx.dq.dropped_channels:
            parts.append("dropped: " + ", ".join(f"{k} [{v}]" for k, v in ctx.dq.dropped_channels.items()))
        if escalated and reason:
            parts.append(f"ESCALATED to ESI-{int(final_esi)} ({reason})")

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return TriageResult(
            encounter_id=ctx.encounter_id,
            patient_id=ctx.patient_id,
            esi_level=final_esi,
            confidence=confidence,
            conformal_set=cset,
            rule_layer_esi=rule_esi,
            learned_layer_esi=learned_esi,
            predicted_resources=features["predicted_resources"],
            contradiction_flag=contradiction,
            escalated=escalated,
            escalation_reason=reason,
            rationale=" | ".join(parts),
            feature_contributions=self._contributions(features, sev, nlp, trace),
            data_quality=ctx.dq,
            latency_ms=latency_ms,
            calibrated_proba=proba.tolist() if hasattr(proba, "tolist") else list(proba),
        )
