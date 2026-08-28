"""
Block 5: Deterministic Safety Floor Rule Layer & Contradiction Detection
========================================================================
Implements the clinical safety floor following ESI 5-level triage guidelines:
- Decision A/B: Immediate life-saving intervention (ESI 1)
- Decision C: High risk / severe pain / age-specific vulnerability (ESI 2)
- Missing-data floor: Insufficient observations ceiling (ESI 3)
- Decision D: Resource count prediction (ESI 3/4/5)
- Asymmetric contradiction detection (patient narrative vs monitor readings)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .age_bands import (
    AgeBand,
    ESILevel,
    MIN_VITALS_FOR_LOW_ACUITY,
)
from .models import PatientContext
from .vitals import shock_index

# Resource-intensive clinical keywords (imaging, IV labs, consults, procedures)
RESOURCE_INTENSIVE_KEYWORDS = [
    "abdominal pain", "flank pain", "fever", "wound", "laceration", "fall",
    "fracture", "dehydration", "vomiting", "diarrhoea", "diarrhea", "dizziness",
    "headache", "asthma", "copd", "back pain", "burn", "allergic", "rash",
    "cellulitis", "abscess", "dysuria", "haematuria", "hematuria",
]

# Minimal-resource complaints (suture removal, refill, cast check, mild rash)
LOW_RESOURCE_KEYWORDS = [
    "suture removal", "stitch removal", "refill", "medication refill",
    "prescription", "dressing change", "paperwork", "work note", "medical clearance",
    "bandage", "splint check", "cast check", "std check", "pregnancy test",
    "isolated rash", "insect bite", "tick bite", "mild sunburn",
]


def predict_resources(
    chief_complaint: str,
    ctx: PatientContext,
    nlp: Dict[str, Any]
) -> float:
    """Predict count of distinct hospital resources required (0, 1, or >= 2)."""
    text = (chief_complaint or "").lower()
    if any(k in text for k in LOW_RESOURCE_KEYWORDS):
        return 0.0
    res = 0.0
    if nlp.get("red_flags"):
        res += 2.0
    if ctx.comorbidities or ctx.immunocompromised or ctx.pregnant:
        res += 1.0
    if len(ctx.prior_visits) >= 2:
        res += 0.5
    if any(k in text for k in RESOURCE_INTENSIVE_KEYWORDS):
        res += 1.5
    if ctx.arrival_mode == "ambulance":
        res += 1.0
    if ctx.age_years >= 65 or ctx.age_years < 1:
        res += 0.5
    return float(min(5.0, res))


def detect_contradiction(
    nlp: Dict[str, Any],
    vitals_score: float,
    vital_sev: Dict[str, float]
) -> Tuple[bool, Optional[str]]:
    """Detect disagreement between self-reported severity and objective vitals.

    Asymmetric:
    - 'mild' self-report with deranged vitals triggers escalation (stoic presentation).
    - 'severe' self-report with normal vitals triggers clinician review but does not de-escalate.
    """
    hint = nlp.get("severity_hint", "unknown")
    worst = max(vital_sev.values(), default=0.0)
    if hint == "mild" and (vitals_score >= 0.4 or worst >= 0.7):
        return True, "patient reports mild symptoms but objective vitals are severely abnormal"
    if hint == "severe" and vitals_score < 0.10 and not nlp["red_flags"]:
        return True, "patient reports severe symptoms not corroborated by normal vitals"
    if nlp["red_flags"] and vitals_score < 0.05 and hint == "mild":
        return True, "red-flag complaint with reassuring vitals and mild self-report"
    return False, None


def rule_layer(
    ctx: PatientContext,
    vitals_score: float,
    vital_sev: Dict[str, float],
    nlp: Dict[str, Any],
    contradiction: bool
) -> Tuple[ESILevel, Dict[str, str]]:
    """Deterministic safety floor implementing standard clinical ESI decision hierarchy."""
    trace: Dict[str, str] = {}
    v = ctx.vitals
    band = ctx.age_band

    # --- Decision A/B: Immediate life-saving intervention? -> ESI 1 ----------
    if v.gcs is not None and v.gcs <= 8:
        trace["gcs_le_8"] = f"GCS {v.gcs} <= 8 (airway threat)"
        return ESILevel.ESI_1, trace
    if v.spo2 is not None and v.spo2 <= 85:
        trace["spo2_critical"] = f"SpO2 {v.spo2}% <= 85%"
        return ESILevel.ESI_1, trace
    if v.sbp is not None and v.sbp < 60:
        trace["profound_hypotension"] = f"SBP {v.sbp} mmHg < 60"
        return ESILevel.ESI_1, trace
    if v.resp_rate is not None and (v.resp_rate < 6 or v.resp_rate > 50):
        trace["apnoea_or_agonal_rr"] = f"RR {v.resp_rate}/min outside [6, 50]"
        return ESILevel.ESI_1, trace
    if v.heart_rate is not None and (v.heart_rate < 30 or v.heart_rate > 220):
        trace["extreme_tachycardia"] = f"HR {v.heart_rate} bpm outside [30, 220]"
        return ESILevel.ESI_1, trace
    if nlp.get("min_esi_claim") == 1:
        flag = next((f for f in nlp["red_flags"] if f in ("cardiac arrest", "unresponsive", "apnoea", "apnea")), "red_flag")
        trace["red_flag_esi1"] = flag
        return ESILevel.ESI_1, trace

    # --- Decision C: High risk / cannot wait? -> ESI 2 -----------------------
    if nlp.get("min_esi_claim") == 2:
        trace["red_flag_esi2"] = ", ".join(nlp["red_flags"])
        return ESILevel.ESI_2, trace
    if vitals_score >= 0.65:
        trace["physiological_instability"] = f"aggregate score {vitals_score:.2f} >= 0.65"
        return ESILevel.ESI_2, trace
    worst_vital = max(vital_sev, key=vital_sev.get) if vital_sev else None
    if worst_vital and vital_sev[worst_vital] >= 0.85:
        trace["single_channel_critical"] = f"{worst_vital} severity {vital_sev[worst_vital]:.2f} >= 0.85"
        return ESILevel.ESI_2, trace
    si = shock_index(v)
    if si is not None and band >= AgeBand.ADULT and si >= 0.95:
        trace["shock_index"] = f"SI {si:.2f} >= 0.95 (occult shock)"
        return ESILevel.ESI_2, trace
    if contradiction:
        trace["narrative_vitals_contradiction"] = "true"
        return ESILevel.ESI_2, trace
    if v.pain_score is not None and (v.pain_score >= 9 or (v.pain_score >= 7 and vitals_score >= 0.30)):
        trace["severe_pain"] = f"{v.pain_score}/10 (aggregate={vitals_score:.2f})"
        return ESILevel.ESI_2, trace
    if band in (AgeBand.NEONATE, AgeBand.INFANT) and v.temp_c is not None and v.temp_c >= 38.0:
        trace["febrile_infant"] = f"{v.temp_c}°C in {band.name}"
        return ESILevel.ESI_2, trace
    if ctx.immunocompromised and v.temp_c is not None and v.temp_c >= 38.0:
        trace["neutropenic_fever_risk"] = f"{v.temp_c}°C, immunocompromised"
        return ESILevel.ESI_2, trace

    # --- Missing-data floor -------------------------------------------------
    n_present = len(v.present_core())
    if n_present < MIN_VITALS_FOR_LOW_ACUITY:
        trace["insufficient_observation"] = f"only {n_present}/5 core vitals recorded"
        return ESILevel.ESI_3, trace

    # --- Decision D: Resource count prediction -> ESI 3/4/5 -----------------
    resources = predict_resources(ctx.chief_complaint, ctx, nlp)
    trace["predicted_resources"] = f"{resources:.1f}"
    if resources >= 2.0 or vitals_score >= 0.25:
        return ESILevel.ESI_3, trace
    if resources >= 1.0 or vitals_score >= 0.10:
        return ESILevel.ESI_4, trace
    return ESILevel.ESI_5, trace
