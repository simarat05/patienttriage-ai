"""
PatientTriage.ai - Emergency Department Triage Decision Support Engine
======================================================================
Accenture Innovation Challenge 2026 | Round 2 | Problem Track 2

Runs top to bottom as a plain standalone script:
    python patienttriage_monolith.py

STATUS: Software as a Medical Device (SaMD) Prototype.
Trained and evaluated on a synthetic cohort calibrated to published MIMIC-IV-ED marginals.
Advisory decision-support tool designed to assist, not replace, clinical judgment.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import logging
import math
import random
import re
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

RANDOM_SEED = 20260821
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("patienttriage")

MODEL_VERSION = "prototype-v0.3"
JURISDICTION = "US-HIPAA"
RETENTION_DAYS = 6 * 365


# ===========================================================================
# BLOCK 1 - Physiological Age-Bands & Reference Bounds
# ===========================================================================

class ESILevel(IntEnum):
    """Emergency Severity Index. 1 = most acute, 5 = least acute."""
    ESI_1 = 1   # Immediate life-saving intervention required (Resuscitation)
    ESI_2 = 2   # High risk / severe pain / severe distress - cannot wait (Emergent)
    ESI_3 = 3   # Stable, >=2 resources predicted (Urgent)
    ESI_4 = 4   # Stable, 1 resource predicted (Less Urgent)
    ESI_5 = 5   # Stable, 0 resources predicted (Non-Urgent)


class AgeBand(IntEnum):
    """PALS/APLS-aligned physiological age bands."""
    NEONATE = 0      # < 28 days
    INFANT = 1       # 28 days - 12 months
    TODDLER = 2      # 1 - 2 years
    PRESCHOOL = 3    # 3 - 5 years
    SCHOOL_AGE = 4   # 6 - 11 years
    ADOLESCENT = 5   # 12 - 17 years
    ADULT = 6        # 18 - 64 years
    OLDER_ADULT = 7  # 65 - 79 years
    GERIATRIC = 8    # 80+ years


AGE_BAND_EDGES: List[Tuple[float, AgeBand]] = [
    (28 / 365.0, AgeBand.NEONATE), (1.0, AgeBand.INFANT), (3.0, AgeBand.TODDLER),
    (6.0, AgeBand.PRESCHOOL), (12.0, AgeBand.SCHOOL_AGE), (18.0, AgeBand.ADOLESCENT),
    (65.0, AgeBand.ADULT), (80.0, AgeBand.OLDER_ADULT), (float("inf"), AgeBand.GERIATRIC),
]


def resolve_age_band(age_years: float) -> AgeBand:
    """Map continuous age in years onto a physiological age band."""
    if age_years is None or not math.isfinite(age_years) or age_years < 0:
        raise ValueError(f"age_years must be a finite non-negative number, got {age_years!r}")
    for edge, band in AGE_BAND_EDGES:
        if age_years < edge:
            return band
    return AgeBand.GERIATRIC


VitalBand = Tuple[float, float, float, float]

VITAL_RANGES: Dict[AgeBand, Dict[str, VitalBand]] = {
    AgeBand.NEONATE: {
        "heart_rate": (100, 180, 80, 220), "resp_rate": (30, 60, 20, 80),
        "sbp": (60, 90, 45, 110), "spo2": (95, 100, 88, 100), "temp_c": (36.5, 37.5, 36.0, 38.0),
    },
    AgeBand.INFANT: {
        "heart_rate": (100, 160, 80, 210), "resp_rate": (30, 53, 18, 75),
        "sbp": (65, 100, 50, 120), "spo2": (95, 100, 88, 100), "temp_c": (36.5, 37.5, 36.0, 39.0),
    },
    AgeBand.TODDLER: {
        "heart_rate": (90, 150, 70, 200), "resp_rate": (22, 37, 15, 60),
        "sbp": (70, 105, 55, 125), "spo2": (95, 100, 88, 100), "temp_c": (36.5, 37.5, 35.5, 39.5),
    },
    AgeBand.PRESCHOOL: {
        "heart_rate": (80, 140, 65, 190), "resp_rate": (20, 28, 14, 50),
        "sbp": (75, 110, 60, 130), "spo2": (95, 100, 88, 100), "temp_c": (36.5, 37.5, 35.5, 40.0),
    },
    AgeBand.SCHOOL_AGE: {
        "heart_rate": (70, 120, 55, 180), "resp_rate": (18, 25, 12, 45),
        "sbp": (80, 115, 65, 140), "spo2": (95, 100, 88, 100), "temp_c": (36.5, 37.5, 35.5, 40.0),
    },
    AgeBand.ADOLESCENT: {
        "heart_rate": (60, 100, 45, 160), "resp_rate": (12, 20, 9, 35),
        "sbp": (90, 120, 70, 160), "spo2": (95, 100, 88, 100), "temp_c": (36.5, 37.5, 35.0, 40.0),
    },
    AgeBand.ADULT: {
        "heart_rate": (60, 100, 40, 150), "resp_rate": (12, 20, 8, 32),
        "sbp": (90, 140, 70, 200), "spo2": (94, 100, 88, 100), "temp_c": (36.0, 37.8, 35.0, 40.0),
    },
    AgeBand.OLDER_ADULT: {
        "heart_rate": (55, 100, 40, 145), "resp_rate": (12, 22, 8, 30),
        "sbp": (100, 145, 80, 200), "spo2": (92, 100, 86, 100), "temp_c": (36.0, 37.8, 35.0, 39.5),
    },
    AgeBand.GERIATRIC: {
        "heart_rate": (55, 100, 40, 140), "resp_rate": (12, 22, 8, 30),
        "sbp": (100, 145, 85, 200), "spo2": (92, 100, 86, 100), "temp_c": (36.0, 37.5, 35.0, 39.0),
    },
}

VITAL_WEIGHTS: Dict[AgeBand, Dict[str, float]] = {
    band: {"heart_rate": 1.0, "resp_rate": 1.3, "sbp": 1.2, "spo2": 1.5, "temp_c": 0.7}
    for band in AgeBand
}
for _b in (AgeBand.OLDER_ADULT, AgeBand.GERIATRIC):
    VITAL_WEIGHTS[_b]["heart_rate"] = 0.6
    VITAL_WEIGHTS[_b]["temp_c"] = 0.5
    VITAL_WEIGHTS[_b]["resp_rate"] = 1.6
for _b in (AgeBand.NEONATE, AgeBand.INFANT, AgeBand.TODDLER):
    VITAL_WEIGHTS[_b]["temp_c"] = 1.2
    VITAL_WEIGHTS[_b]["resp_rate"] = 1.5

SENSOR_PLAUSIBLE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "heart_rate": (10, 300), "resp_rate": (0, 80), "sbp": (20, 300),
    "spo2": (10, 100), "temp_c": (20.0, 44.0), "pain_score": (0, 10),
}

SAFE_WAIT_MINUTES: Dict[ESILevel, int] = {
    ESILevel.ESI_1: 0, ESILevel.ESI_2: 10, ESILevel.ESI_3: 30,
    ESILevel.ESI_4: 60, ESILevel.ESI_5: 120,
}

REASSESS_INTERVAL_MINUTES: Dict[ESILevel, int] = {
    ESILevel.ESI_1: 0, ESILevel.ESI_2: 10, ESILevel.ESI_3: 30,
    ESILevel.ESI_4: 60, ESILevel.ESI_5: 60,
}

UNDER_TRIAGE_WEIGHT = 2.0
OVER_TRIAGE_WEIGHT = 1.0
CONFIDENCE_ESCALATION_THRESHOLD = 0.50
CONFORMAL_ALPHA = 0.07
ACUTE_MASS_THRESHOLD = 0.35
ESCALATION_FLOOR = ESILevel.ESI_2
DAMPING = 0.33
MIN_VITALS_FOR_LOW_ACUITY = 3

AGE_SPANS = ["< 28 days", "28 d - 12 mo", "1 - 2 yr", "3 - 5 yr", "6 - 11 yr",
             "12 - 17 yr", "18 - 64 yr", "65 - 79 yr", "80+ yr"]
VITAL_LABELS = {"heart_rate": "Heart rate (bpm)", "resp_rate": "Breaths/min",
                "sbp": "Systolic BP", "spo2": "Oxygen sat (%)", "temp_c": "Temp (°C)"}


def vital_reference_table() -> pd.DataFrame:
    rows = []
    for band, span in zip(AgeBand, AGE_SPANS):
        row = {"Age band": band.name.replace("_", " ").title(), "Age": span}
        for vital, (n_lo, n_hi, _, _) in VITAL_RANGES[band].items():
            fmt = "{:.1f}" if vital == "temp_c" else "{:.0f}"
            row[VITAL_LABELS[vital]] = f"{fmt.format(n_lo)} - {fmt.format(n_hi)}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Age band")


# ===========================================================================
# BLOCK 2 - Data Models & Fail-Degraded Validation
# ===========================================================================

class TriageEngineError(Exception):
    pass


class MalformedPayloadError(TriageEngineError):
    pass


@dataclass
class VitalSigns:
    heart_rate: Optional[float] = None
    resp_rate: Optional[float] = None
    sbp: Optional[float] = None
    dbp: Optional[float] = None
    spo2: Optional[float] = None
    temp_c: Optional[float] = None
    gcs: Optional[int] = None
    pain_score: Optional[float] = None
    captured_at: Optional[datetime] = None

    CORE = ("heart_rate", "resp_rate", "sbp", "spo2", "temp_c")

    def present_core(self) -> List[str]:
        return [k for k in self.CORE if getattr(self, k) is not None]


@dataclass
class DataQualityReport:
    dropped_channels: Dict[str, str] = field(default_factory=dict)
    missing_core: List[str] = field(default_factory=list)
    stale_vitals_minutes: Optional[float] = None
    timestamp_warnings: List[str] = field(default_factory=list)
    assumed_contemporaneous: bool = False
    completeness: float = 1.0

    @property
    def degraded(self) -> bool:
        return bool(self.dropped_channels or self.missing_core or self.timestamp_warnings)


@dataclass
class PatientContext:
    patient_id: str
    age_years: float
    chief_complaint: str
    vitals: VitalSigns
    sex: Optional[str] = None
    arrival_mode: str = "walk_in"
    prior_visits: List[Dict[str, Any]] = field(default_factory=list)
    comorbidities: List[str] = field(default_factory=list)
    immunocompromised: bool = False
    pregnant: bool = False
    encounter_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    intake_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    dq: DataQualityReport = field(default_factory=DataQualityReport)

    @property
    def has_history(self) -> bool:
        return len(self.prior_visits) > 0

    @property
    def age_band(self) -> AgeBand:
        return resolve_age_band(self.age_years)


@dataclass
class TriageResult:
    encounter_id: str
    patient_id: str
    esi_level: ESILevel
    confidence: float
    conformal_set: List[int]
    rule_layer_esi: ESILevel
    learned_layer_esi: ESILevel
    predicted_resources: float
    contradiction_flag: bool
    escalated: bool
    escalation_reason: Optional[str]
    rationale: str
    feature_contributions: Dict[str, float]
    data_quality: DataQualityReport
    latency_ms: float = 0.0
    model_version: str = MODEL_VERSION
    scored_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def needs_review(self) -> bool:
        return bool(self.escalation_reason) or self.contradiction_flag or self.data_quality.degraded

    def to_row(self) -> Dict[str, Any]:
        return {
            "encounter_id": self.encounter_id, "patient_id": self.patient_id,
            "esi": int(self.esi_level), "confidence": round(self.confidence, 3),
            "conformal_set": self.conformal_set, "rule_esi": int(self.rule_layer_esi),
            "learned_esi": int(self.learned_layer_esi), "resources": round(self.predicted_resources, 2),
            "contradiction": self.contradiction_flag, "escalated": self.escalated,
            "needs_review": self.needs_review, "escalation_reason": self.escalation_reason,
            "degraded_data": self.data_quality.degraded, "completeness": round(self.data_quality.completeness, 2),
            "latency_ms": round(self.latency_ms, 2),
        }


def _coerce_float(value: Any, field_name: str, dq: DataQualityReport) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        dq.dropped_channels[field_name] = f"unparseable value {value!r}"
        return None
    if not math.isfinite(f):
        dq.dropped_channels[field_name] = f"non-finite value {value!r}"
        return None
    return f


def _coerce_timestamp(value: Any, field_name: str, dq: DataQualityReport) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        dq.timestamp_warnings.append(f"unparseable timestamp {value!r} in {field_name}")
        return None


def validate_vitals(vitals: VitalSigns, dq: DataQualityReport) -> VitalSigns:
    for field_name, (lo, hi) in SENSOR_PLAUSIBLE_BOUNDS.items():
        v = getattr(vitals, field_name, None)
        if v is not None and not (lo <= v <= hi):
            dq.dropped_channels[field_name] = f"implausible {v} outside [{lo}, {hi}]"
            setattr(vitals, field_name, None)
    if vitals.sbp is not None and vitals.dbp is not None and vitals.dbp >= vitals.sbp:
        dq.dropped_channels["bp_cuff"] = f"DBP ({vitals.dbp}) >= SBP ({vitals.sbp}); dropping DBP"
        vitals.dbp = None
    present = vitals.present_core()
    dq.missing_core = [k for k in VitalSigns.CORE if k not in present]
    dq.completeness = len(present) / len(VitalSigns.CORE)
    return vitals


def validate_timestamps(ctx: PatientContext, max_staleness_min: float = 60.0, skew_tolerance_s: float = 120.0):
    v_ts = ctx.vitals.captured_at
    if v_ts is None:
        ctx.dq.assumed_contemporaneous = True
        return
    delta_s = (ctx.intake_timestamp - v_ts).total_seconds()
    if delta_s < -skew_tolerance_s:
        ctx.dq.timestamp_warnings.append(f"vitals timestamped {abs(delta_s)/60:.1f} min AFTER intake (clock skew)")
    age_min = max(delta_s, 0.0) / 60.0
    ctx.dq.stale_vitals_minutes = age_min
    if age_min > max_staleness_min:
        ctx.dq.timestamp_warnings.append(f"vitals are {age_min:.0f} min old (> {max_staleness_min:.0f} min)")


def parse_payload(payload: Dict[str, Any]) -> PatientContext:
    if not isinstance(payload, dict):
        raise MalformedPayloadError(f"payload must be a dict, got {type(payload).__name__}")
    for f in ("patient_id", "age_years"):
        if f not in payload or payload[f] is None:
            raise MalformedPayloadError(f"missing required field '{f}'")
    dq = DataQualityReport()
    try:
        age = float(payload["age_years"])
    except (TypeError, ValueError) as exc:
        raise MalformedPayloadError(f"'age_years' must be numeric, got {payload['age_years']!r}") from exc
    if not (0 <= age <= 130):
        raise MalformedPayloadError(f"'age_years' implausible: {age}")

    cc = payload.get("chief_complaint")
    if cc is None:
        cc = ""
        dq.dropped_channels["chief_complaint"] = "absent - scored on vitals only"
    elif not isinstance(cc, str):
        cc = str(cc)
        dq.timestamp_warnings.append("chief_complaint coerced to string")

    raw_v = payload.get("vitals") or {}
    if not isinstance(raw_v, dict):
        dq.dropped_channels["vitals"] = "vitals was not an object"
        raw_v = {}

    vitals = VitalSigns(
        heart_rate=_coerce_float(raw_v.get("heart_rate"), "heart_rate", dq),
        resp_rate=_coerce_float(raw_v.get("resp_rate"), "resp_rate", dq),
        sbp=_coerce_float(raw_v.get("sbp"), "sbp", dq),
        dbp=_coerce_float(raw_v.get("dbp"), "dbp", dq),
        spo2=_coerce_float(raw_v.get("spo2"), "spo2", dq),
        temp_c=_coerce_float(raw_v.get("temp_c"), "temp_c", dq),
        gcs=(lambda x: int(x) if x is not None else None)(_coerce_float(raw_v.get("gcs"), "gcs", dq)),
        pain_score=_coerce_float(raw_v.get("pain_score"), "pain_score", dq),
        captured_at=_coerce_timestamp(raw_v.get("captured_at"), "vitals.captured_at", dq),
    )

    ctx = PatientContext(
        patient_id=str(payload["patient_id"]), age_years=age, chief_complaint=cc, vitals=vitals,
        sex=payload.get("sex"), arrival_mode=str(payload.get("arrival_mode", "walk_in")),
        prior_visits=list(payload.get("prior_visits") or []),
        comorbidities=list(payload.get("comorbidities") or []),
        immunocompromised=bool(payload.get("immunocompromised", False)),
        pregnant=bool(payload.get("pregnant", False)),
        intake_timestamp=_coerce_timestamp(payload.get("intake_timestamp"), "intake_timestamp", dq)
        or datetime.now(timezone.utc),
        dq=dq,
    )
    ctx.vitals = validate_vitals(ctx.vitals, ctx.dq)
    validate_timestamps(ctx)
    return ctx


# ===========================================================================
# BLOCK 3 - Vital-Sign Acuity Engine & Dominant-Channel Aggregation
# ===========================================================================

def vital_severity(name: str, value: float, band: AgeBand) -> float:
    band_def = VITAL_RANGES[band].get(name)
    if band_def is None:
        return 0.0
    n_lo, n_hi, c_lo, c_hi = band_def
    if n_lo <= value <= n_hi:
        return 0.0
    if value < n_lo:
        span = max(n_lo - c_lo, 1e-6)
        return float(min(1.0, (n_lo - value) / span))
    span = max(c_hi - n_hi, 1e-6)
    return float(min(1.0, (value - n_hi) / span))


def gcs_severity(gcs: Optional[int]) -> float:
    if gcs is None:
        return 0.0
    if gcs <= 8:
        return 1.0
    return float(max(0.0, (15 - gcs) / 7.0))


def shock_index(vitals: VitalSigns) -> Optional[float]:
    if vitals.heart_rate and vitals.sbp and vitals.sbp > 0:
        return vitals.heart_rate / vitals.sbp
    return None


def score_vitals(vitals: VitalSigns, band: AgeBand) -> Tuple[float, Dict[str, float]]:
    sev: Dict[str, float] = {}
    for name in VitalSigns.CORE:
        v = getattr(vitals, name)
        if v is not None:
            sev[name] = vital_severity(name, v, band)
    if vitals.gcs is not None:
        sev["gcs"] = gcs_severity(vitals.gcs)
    if vitals.pain_score is not None:
        sev["pain_score"] = float(max(0.0, (vitals.pain_score - 4) / 6.0))

    if not sev:
        return 0.0, {}

    weights = VITAL_WEIGHTS[band]
    weighted = {n: min(1.0, weights.get(n, 1.0 if n == "gcs" else 0.5) * s) for n, s in sev.items()}
    top_name = max(weighted, key=weighted.get)
    top = weighted[top_name]

    survival = 1.0
    for name, ws in weighted.items():
        if name == top_name:
            continue
        survival *= (1.0 - min(0.99, DAMPING * ws))
    remainder = 1.0 - survival
    aggregate = float(min(1.0, 1.0 - (1.0 - top) * (1.0 - remainder)))
    return aggregate, sev


# ===========================================================================
# BLOCK 4 - Clinical NLP Extractor & Assertion Engine
# ===========================================================================

RED_FLAG_ONTOLOGY: Dict[str, Tuple[str, int]] = {
    "unresponsive": ("airway_neuro", 1), "not breathing": ("airway", 1),
    "apnoea": ("airway", 1), "apnea": ("airway", 1), "anaphylaxis": ("airway", 1),
    "active seizure": ("neuro", 1), "cardiac arrest": ("cardiac", 1),
    "severe bleeding": ("haemorrhage", 1), "uncontrolled bleeding": ("haemorrhage", 1),
    "chest pain": ("cardiac", 2), "crushing pain": ("cardiac", 2),
    "shortness of breath": ("respiratory", 2), "difficulty breathing": ("respiratory", 2),
    "can't breathe": ("respiratory", 2), "cannot breathe": ("respiratory", 2),
    "stroke": ("neuro", 2), "facial droop": ("neuro", 2), "slurred speech": ("neuro", 2),
    "weakness one side": ("neuro", 2), "worst headache": ("neuro", 2),
    "thunderclap": ("neuro", 2), "seizure": ("neuro", 2), "confusion": ("neuro", 2),
    "altered mental": ("neuro", 2), "suicidal": ("psych", 2), "self harm": ("psych", 2),
    "overdose": ("tox", 2), "poisoning": ("tox", 2), "testicular pain": ("time_critical_surgical", 2),
    "vaginal bleeding": ("obstetric", 2), "syncope": ("cardiac", 2), "passed out": ("cardiac", 2),
    "fainted": ("cardiac", 2), "sepsis": ("infection", 2), "stiff neck": ("infection", 2),
    "petechial rash": ("infection", 2), "non-blanching rash": ("infection", 2),
}

NEGATION_TRIGGERS = ["no ", "not ", "denies", "denied", "without", "negative for", "ruled out", "free of", "resolved", "no longer", "never had", "absent", "nil "]
NEGATION_TERMINATORS = ["but ", "however", "although", "except", "relief", "worse", "still"]
NEGATION_WINDOW = 6
HISTORY_TRIGGERS = ["history of", "hx of", "previous", "past", "prior", "chronic", "known"]
FAMILY_TRIGGERS = ["family history", "mother", "father", "brother", "sister", "husband", "wife"]
SEVERITY_LEXICON = {
    "severe": ["severe", "worst", "excruciating", "unbearable", "crushing", "agonising", "agonizing", "10/10"],
    "moderate": ["moderate", "worsening", "getting worse", "significant", "persistent"],
    "mild": ["mild", "slight", "minor", "a bit", "small", "little", "manageable"],
}


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9''/]+", text.lower())


def _assertion_status(text_lower: str, term: str) -> str:
    idx = text_lower.find(term)
    if idx == -1:
        return "absent"
    prefix = text_lower[:idx]
    window = " ".join(_tokens(prefix)[-NEGATION_WINDOW:])
    if any(f in prefix[-60:] for f in FAMILY_TRIGGERS):
        return "family"
    if any(h in window for h in HISTORY_TRIGGERS):
        return "historical"
    if any(t.strip() in window.split() or t in window for t in NEGATION_TRIGGERS):
        padded = window + " "
        if not any(term_ in padded for term_ in NEGATION_TERMINATORS):
            return "negated"
    return "present"


class ClinicalNLPExtractor:
    def __init__(self, llm_fn: Optional[Callable[[str], dict]] = None, timeout_s: float = 0.4):
        self.llm_fn = llm_fn
        self.timeout_s = timeout_s

    def extract(self, chief_complaint: str) -> Dict[str, Any]:
        if self.llm_fn is not None:
            try:
                out = self.llm_fn(chief_complaint)
                if isinstance(out, dict) and "red_flags" in out:
                    out["source"] = "llm"
                    return out
            except Exception as exc:
                log.warning("LLM extraction failed (%s); fallback to deterministic", exc)
        return self._deterministic(chief_complaint)

    def _deterministic(self, chief_complaint: str) -> Dict[str, Any]:
        text = (chief_complaint or "").lower().strip()
        present, negated, historical = [], [], []
        min_esi_claim = 5
        categories: Set[str] = set()

        for term, (category, min_esi) in RED_FLAG_ONTOLOGY.items():
            if term not in text:
                continue
            status = _assertion_status(text, term)
            if status == "present":
                present.append(term)
                categories.add(category)
                min_esi_claim = min(min_esi_claim, min_esi)
            elif status == "negated":
                negated.append(term)
            elif status in ("historical", "family"):
                historical.append(term)

        severity_hint = "unknown"
        for level in ("severe", "moderate", "mild"):
            if any(w in text for w in SEVERITY_LEXICON[level]):
                severity_hint = level
                break

        return {
            "red_flags": present, "negated_flags": negated, "historical_flags": historical,
            "categories": sorted(categories), "min_esi_claim": min_esi_claim,
            "severity_hint": severity_hint, "token_count": len(_tokens(text)),
            "raw_text": chief_complaint, "source": "deterministic",
        }


# ===========================================================================
# BLOCK 5 - Deterministic Safety Floor Rule Layer
# ===========================================================================

RESOURCE_INTENSIVE_KEYWORDS = [
    "abdominal pain", "flank pain", "fever", "wound", "laceration", "fall",
    "fracture", "dehydration", "vomiting", "diarrhoea", "diarrhea", "dizziness",
    "headache", "asthma", "copd", "back pain", "burn", "allergic", "rash",
    "cellulitis", "abscess", "dysuria", "haematuria", "hematuria",
]

LOW_RESOURCE_KEYWORDS = [
    "suture removal", "stitch removal", "refill", "medication refill",
    "prescription", "dressing change", "paperwork", "work note", "medical clearance",
    "bandage", "splint check", "cast check", "std check", "pregnancy test",
]


def predict_resources(chief_complaint: str, ctx: PatientContext, nlp: Dict[str, Any]) -> float:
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


def detect_contradiction(nlp: Dict[str, Any], vitals_score: float, vital_sev: Dict[str, float]) -> Tuple[bool, Optional[str]]:
    hint = nlp.get("severity_hint", "unknown")
    worst = max(vital_sev.values(), default=0.0)
    if hint == "mild" and (vitals_score >= 0.4 or worst >= 0.7):
        return True, "patient reports mild symptoms but objective vitals are severely abnormal"
    if hint == "severe" and vitals_score < 0.10 and not nlp["red_flags"]:
        return True, "patient reports severe symptoms not corroborated by vitals"
    if nlp["red_flags"] and vitals_score < 0.05 and hint == "mild":
        return True, "red-flag complaint with reassuring vitals and mild self-report"
    return False, None


def rule_layer(ctx: PatientContext, vitals_score: float, vital_sev: Dict[str, float],
               nlp: Dict[str, Any], contradiction: bool) -> Tuple[ESILevel, Dict[str, str]]:
    trace: Dict[str, str] = {}
    v = ctx.vitals
    band = ctx.age_band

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
        trace["red_flag_esi1"] = "immediate life-saving intervention indicated"
        return ESILevel.ESI_1, trace

    if nlp.get("min_esi_claim") == 2:
        trace["red_flag_esi2"] = ", ".join(nlp["red_flags"])
        return ESILevel.ESI_2, trace
    if vitals_score >= 0.65:
        trace["physiological_instability"] = f"aggregate {vitals_score:.2f} >= 0.65"
        return ESILevel.ESI_2, trace
    worst_vital = max(vital_sev, key=vital_sev.get) if vital_sev else None
    if worst_vital and vital_sev[worst_vital] >= 0.85:
        trace["single_channel_critical"] = f"{worst_vital} {vital_sev[worst_vital]:.2f} >= 0.85"
        return ESILevel.ESI_2, trace
    si = shock_index(v)
    if si is not None and band >= AgeBand.ADULT and si >= 0.95:
        trace["shock_index"] = f"SI {si:.2f} >= 0.95"
        return ESILevel.ESI_2, trace
    if contradiction:
        trace["narrative_vitals_contradiction"] = "true"
        return ESILevel.ESI_2, trace
    if v.pain_score is not None and (v.pain_score >= 9 or (v.pain_score >= 7 and vitals_score >= 0.30)):
        trace["severe_pain"] = f"{v.pain_score}/10"
        return ESILevel.ESI_2, trace
    if band in (AgeBand.NEONATE, AgeBand.INFANT) and v.temp_c is not None and v.temp_c >= 38.0:
        trace["febrile_infant"] = f"{v.temp_c}°C in {band.name}"
        return ESILevel.ESI_2, trace
    if ctx.immunocompromised and v.temp_c is not None and v.temp_c >= 38.0:
        trace["neutropenic_fever_risk"] = f"{v.temp_c}°C, immunocompromised"
        return ESILevel.ESI_2, trace

    n_present = len(v.present_core())
    if n_present < MIN_VITALS_FOR_LOW_ACUITY:
        trace["insufficient_observation"] = f"only {n_present}/5 core vitals"
        return ESILevel.ESI_3, trace

    resources = predict_resources(ctx.chief_complaint, ctx, nlp)
    trace["predicted_resources"] = f"{resources:.1f}"
    if resources >= 2.0 or vitals_score >= 0.25:
        return ESILevel.ESI_3, trace
    if resources >= 1.0 or vitals_score >= 0.10:
        return ESILevel.ESI_4, trace
    return ESILevel.ESI_5, trace


# ===========================================================================
# BLOCK 6 - Synthetic Cohort & Edge Case Generator
# ===========================================================================

MIMIC_ACUITY_MIX: Dict[int, float] = {1: 0.015, 2: 0.165, 3: 0.570, 4: 0.220, 5: 0.030}

COMPLAINT_BANK: Dict[int, List[str]] = {
    1: ["unresponsive at home", "cardiac arrest in transit", "severe anaphylaxis", "apnoea post seizure"],
    2: ["crushing chest pain radiating to left arm", "severe shortness of breath", "stroke symptoms", "sudden thunderclap headache", "suicidal with plan"],
    3: ["moderate abdominal pain for two days", "flank pain and dysuria, fever", "asthma flare", "closed wrist deformity"],
    4: ["ankle sprain while running", "minor forearm laceration", "sore throat for three days", "mild head injury"],
    5: ["suture removal", "dressing change for chronic ulcer", "medication refill request"],
}

EDGE_CASES: List[Dict[str, Any]] = [
    {"case": "E01 geriatric occult shock, mild self-report", "expected_esi": 2, "patient_id": "EDGE01", "age_years": 72, "chief_complaint": "mild ankle pain after a fall", "arrival_mode": "walk_in", "vitals": {"heart_rate": 142, "resp_rate": 24, "sbp": 88, "spo2": 89, "temp_c": 37.1, "gcs": 15, "pain_score": 3}, "prior_visits": []},
    {"case": "E02 isolated hypoxia, everything else normal", "expected_esi": 1, "patient_id": "EDGE02", "age_years": 45, "chief_complaint": "feeling a bit breathless", "arrival_mode": "walk_in", "vitals": {"heart_rate": 78, "resp_rate": 18, "sbp": 122, "spo2": 82, "temp_c": 37.0, "gcs": 15}},
    {"case": "E03 febrile infant 38.5C", "expected_esi": 2, "patient_id": "EDGE03", "age_years": 0.25, "chief_complaint": "fever and fussy", "arrival_mode": "walk_in", "vitals": {"heart_rate": 165, "resp_rate": 48, "sbp": 82, "spo2": 97, "temp_c": 38.5}},
    {"case": "E04 same fever, 75yo", "expected_esi": 3, "patient_id": "EDGE04", "age_years": 75, "chief_complaint": "fever and cough for a week", "arrival_mode": "walk_in", "vitals": {"heart_rate": 92, "resp_rate": 20, "sbp": 128, "spo2": 95, "temp_c": 38.5}, "prior_visits": [{"visit_id": "v1", "esi": 3}]},
    {"case": "E05 zero-history unmeasured patient", "expected_esi": 3, "patient_id": "EDGE05", "age_years": 38, "chief_complaint": "abdominal pain for two days", "arrival_mode": "walk_in", "vitals": {}},
    {"case": "E06 negated red flag ('denies chest pain')", "expected_esi": 4, "patient_id": "EDGE06", "age_years": 29, "chief_complaint": "ankle sprain, denies chest pain", "arrival_mode": "walk_in", "vitals": {"heart_rate": 76, "resp_rate": 16, "sbp": 118, "spo2": 99, "temp_c": 36.8, "pain_score": 4}},
]


def _sample_vitals(true_esi: int, band: AgeBand, rng: np.random.Generator) -> Dict[str, float]:
    ranges = VITAL_RANGES[band]
    push = {1: 1.05, 2: 0.55, 3: 0.22, 4: 0.08, 5: 0.0}[true_esi]
    n_abnormal = {1: rng.integers(3, 6), 2: rng.integers(2, 4), 3: rng.integers(1, 3), 4: rng.integers(0, 2), 5: 0}[true_esi]
    affected = set(rng.choice(list(VitalSigns.CORE), size=int(n_abnormal), replace=False)) if n_abnormal else set()
    out: Dict[str, float] = {}
    for name in VitalSigns.CORE:
        n_lo, n_hi, c_lo, c_hi = ranges[name]
        if name not in affected:
            out[name] = float(rng.uniform(n_lo, n_hi))
            continue
        direction = -1 if name in ("sbp", "spo2") else rng.choice([-1, 1], p=[0.25, 0.75])
        p = max(0.02, push + rng.normal(0, 0.10))
        val = (n_lo - p * (n_lo - c_lo)) if direction < 0 else (n_hi + p * (c_hi - n_hi))
        lo_b, hi_b = SENSOR_PLAUSIBLE_BOUNDS[name]
        out[name] = float(np.clip(val, lo_b, hi_b))
    out["temp_c"] = float(np.clip(out["temp_c"], 34.0, 42.0))
    out["spo2"] = float(np.clip(out["spo2"], 60, 100))
    out["gcs"] = int(np.clip(rng.normal({1: 9, 2: 14, 3: 15, 4: 15, 5: 15}[true_esi], 1.2), 3, 15))
    out["pain_score"] = float(np.clip(rng.normal({1: 6, 2: 7, 3: 5, 4: 4, 5: 1}[true_esi], 2.2), 0, 10))
    return out


def _nurse_label(true_esi: int, ctx_bits: dict, rng: np.random.Generator) -> int:
    label = true_esi
    p_under = 0.10
    if ctx_bits["age_band"] >= AgeBand.OLDER_ADULT:
        p_under += 0.09
    if ctx_bits["severity_hint"] == "mild":
        p_under += 0.08
    if ctx_bits["arrival_mode"] == "walk_in":
        p_under += 0.05
    if ctx_bits["band_is_paediatric"]:
        p_under += 0.04
    r = rng.random()
    if r < p_under and label < 5:
        label += 1
    elif r < p_under + 0.12 and label > 1:
        label -= 1
    return int(np.clip(label, 1, 5))


def generate_cohort(n: int, seed: int = RANDOM_SEED, missingness: float = 0.18, surge: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    levels = list(MIMIC_ACUITY_MIX)
    probs = np.array([MIMIC_ACUITY_MIX[k] for k in levels], dtype=float)
    probs /= probs.sum()

    for i in range(n):
        true_esi = int(rng.choice(levels, p=probs))
        u = rng.random()
        if u < 0.05:
            age = float(rng.uniform(0, 1))
        elif u < 0.20:
            age = float(rng.uniform(1, 18))
        elif u < 0.78:
            age = float(rng.uniform(18, 65))
        else:
            age = float(rng.uniform(65, 96))
        band = resolve_age_band(age)

        complaint = str(rng.choice(COMPLAINT_BANK[true_esi]))
        if rng.random() < 0.12 and true_esi <= 3:
            complaint = "mild " + complaint
        severity_hint = "severe" if any(w in complaint for w in SEVERITY_LEXICON["severe"]) else "mild" if "mild" in complaint else "unknown"
        arrival = str(rng.choice(["ambulance", "walk_in", "transfer"], p=[0.42, 0.55, 0.03] if true_esi <= 2 else [0.10, 0.88, 0.02]))
        vit = _sample_vitals(true_esi, band, rng)

        miss_p = missingness * (1.6 if surge else 1.0) * (1.3 if arrival == "ambulance" else 1.0)
        for k in list(VitalSigns.CORE) + ["pain_score"]:
            if rng.random() < miss_p:
                vit[k] = None
        if rng.random() < 0.03:
            vit[str(rng.choice(list(VitalSigns.CORE)))] = float(rng.choice([0.0, 999.0, -5.0]))

        has_hist = rng.random() < 0.50
        prior = [{"visit_id": f"v{j}", "esi": int(rng.integers(2, 6))} for j in range(int(rng.integers(1, 4)))] if has_hist else []
        comorb = list(rng.choice(["diabetes", "copd", "chf", "ckd", "cancer"], size=int(rng.integers(0, 3)), replace=False)) if has_hist else []

        nurse = _nurse_label(true_esi, {"age_band": band, "severity_hint": severity_hint, "arrival_mode": arrival, "band_is_paediatric": band <= AgeBand.ADOLESCENT}, rng)

        p_adm = {1: 0.95, 2: 0.62, 3: 0.28, 4: 0.06, 5: 0.01}[true_esi]
        p_icu = {1: 0.72, 2: 0.18, 3: 0.03, 4: 0.004, 5: 0.0}[true_esi]
        p_crit = {1: 0.90, 2: 0.30, 3: 0.05, 4: 0.005, 5: 0.0}[true_esi]

        rows.append({
            "patient_id": f"SYN{i:05d}", "age_years": round(age, 2), "sex": str(rng.choice(["F", "M"])),
            "chief_complaint": complaint, "arrival_mode": arrival,
            "vitals": {**vit, "captured_at": None}, "prior_visits": prior, "comorbidities": comorb,
            "immunocompromised": bool("cancer" in comorb and rng.random() < 0.6),
            "pregnant": bool(rng.random() < 0.03 and 15 <= age <= 45),
            "true_esi": true_esi, "nurse_esi": nurse, "admitted": int(rng.random() < p_adm),
            "icu_24h": int(rng.random() < p_icu), "critical_intervention": int(rng.random() < p_crit),
            "surge": int(surge),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# BLOCK 7 - Feature Engineering & Asymmetric Cost Model
# ===========================================================================

FEATURE_NAMES = [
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
    v, band = ctx.vitals, ctx.age_band
    agg, sev = score_vitals(v, band)
    si = shock_index(v)
    return {
        "age_years": ctx.age_years, "age_band": float(band),
        "is_paediatric": float(band <= AgeBand.ADOLESCENT), "is_geriatric": float(band >= AgeBand.OLDER_ADULT),
        "hr_sev": sev.get("heart_rate", np.nan), "rr_sev": sev.get("resp_rate", np.nan),
        "sbp_sev": sev.get("sbp", np.nan), "spo2_sev": sev.get("spo2", np.nan),
        "temp_sev": sev.get("temp_c", np.nan), "gcs_sev": sev.get("gcs", np.nan),
        "pain_sev": sev.get("pain_score", np.nan),
        "vitals_aggregate": agg, "worst_channel": max(sev.values(), default=0.0),
        "shock_index": si if si is not None else np.nan,
        "n_vitals_present": float(len(v.present_core())), "completeness": ctx.dq.completeness,
        "has_history": float(ctx.has_history), "n_prior_visits": float(len(ctx.prior_visits)),
        "n_comorbidities": float(len(ctx.comorbidities)), "immunocompromised": float(ctx.immunocompromised),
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


def featurize_frame(df: pd.DataFrame, extractor: ClinicalNLPExtractor) -> Tuple[np.ndarray, List[PatientContext]]:
    rows, contexts = [], []
    for rec in df.to_dict("records"):
        ctx = parse_payload(rec)
        nlp = extractor.extract(ctx.chief_complaint)
        rows.append(build_features(ctx, nlp))
        contexts.append(ctx)
    return pd.DataFrame(rows)[FEATURE_NAMES].to_numpy(dtype=float), contexts


def build_cost_matrix(under_w: float = UNDER_TRIAGE_WEIGHT, over_w: float = OVER_TRIAGE_WEIGHT) -> np.ndarray:
    C = np.zeros((5, 5))
    for t in range(5):
        for p in range(5):
            gap = p - t
            if gap > 0:
                C[t, p] = under_w * (gap ** 1.25) * (1.0 + 0.25 * (4 - t))
            elif gap < 0:
                C[t, p] = over_w * abs(gap)
    return C


COST_MATRIX = build_cost_matrix()


def bayes_decision(proba: np.ndarray, cost: np.ndarray = COST_MATRIX) -> np.ndarray:
    return np.argmin(proba @ cost, axis=1) + 1


def outcome_corrected_label(row: pd.Series) -> int:
    label = int(row["nurse_esi"])
    if row.get("icu_24h", 0) == 1 or row.get("critical_intervention", 0) == 1:
        label = min(label, 2)
    if row.get("icu_24h", 0) == 1 and row.get("critical_intervention", 0) == 1:
        label = min(label, 1 if row.get("true_esi", 5) == 1 else 2)
    if row.get("admitted", 0) == 1:
        label = min(label, 3)
    return int(label)


def fit_model(X_: np.ndarray, y_: np.ndarray, acuity_weighting: bool = True):
    w = None
    if acuity_weighting:
        w = np.array([{1: 12.0, 2: 4.0, 3: 1.0, 4: 1.0, 5: 1.5}[int(v)] for v in y_])
    if _HAS_XGB:
        m = XGBClassifier(
            n_estimators=350, max_depth=5, learning_rate=0.07, subsample=0.85,
            colsample_bytree=0.85, reg_lambda=1.5, min_child_weight=3,
            random_state=RANDOM_SEED, eval_metric="mlogloss"
        )
        m.fit(X_, y_ - 1, sample_weight=w)
        return m
    else:
        m = HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.07,
            l2_regularization=1.5, random_state=RANDOM_SEED
        )
        m.fit(X_, y_, sample_weight=w)
        return m


# ===========================================================================
# BLOCK 8 - Calibration & Conformal Prediction
# ===========================================================================

class VectorCalibrator:
    def __init__(self):
        self.iso: List[IsotonicRegression] = []

    def fit(self, proba: np.ndarray, y: np.ndarray) -> "VectorCalibrator":
        self.iso = []
        for k in range(proba.shape[1]):
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            ir.fit(proba[:, k], (y == k + 1).astype(float))
            self.iso.append(ir)
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        out = np.column_stack([ir.predict(proba[:, k]) for k, ir in enumerate(self.iso)])
        out = np.clip(out, 1e-6, 1.0)
        return out / out.sum(axis=1, keepdims=True)


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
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
    MIN_CLASS_N = 100
    MAX_THRESHOLD = 0.995

    def __init__(self, alpha: float = CONFORMAL_ALPHA):
        self.alpha = alpha
        self.q: Dict[int, float] = {}

    @staticmethod
    def _aps_scores(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
        order = np.argsort(-proba, axis=1)
        sorted_p = np.take_along_axis(proba, order, axis=1)
        cum = np.cumsum(sorted_p, axis=1)
        rank = np.argmax(order == (y[:, None] - 1), axis=1)
        return cum[np.arange(len(y)), rank]

    def fit(self, proba_cal: np.ndarray, y_cal: np.ndarray) -> "OrdinalConformal":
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


# ===========================================================================
# BLOCK 9 - Triage Inference Engine & Decision Router
# ===========================================================================

class TriageInferenceEngine:
    def __init__(self, model=None, calibrator: Optional[VectorCalibrator] = None,
                 conformal: Optional[OrdinalConformal] = None, extractor: Optional[ClinicalNLPExtractor] = None,
                 cost_matrix: np.ndarray = COST_MATRIX, confidence_threshold: float = CONFIDENCE_ESCALATION_THRESHOLD):
        self.model = model
        self.calibrator = calibrator
        self.conformal = conformal
        self.extractor = extractor or ClinicalNLPExtractor()
        self.cost_matrix = cost_matrix
        self.confidence_threshold = confidence_threshold

    def _learned(self, features: Dict[str, float]) -> Tuple[ESILevel, np.ndarray, List[int]]:
        if self.model is None:
            return ESILevel.ESI_3, np.array([0.02, 0.18, 0.55, 0.20, 0.05]), [1, 2, 3, 4, 5]
        row = np.array([[features[k] for k in FEATURE_NAMES]], dtype=float)
        raw_p = self.model.predict_proba(row)
        proba = self.calibrator.transform(raw_p)[0] if self.calibrator else raw_p[0]
        cset = self.conformal.predict_set(proba[None, :])[0] if self.conformal else [1, 2, 3, 4, 5]
        level = ESILevel(int(bayes_decision(proba[None, :], self.cost_matrix)[0]))
        return level, proba, cset

    @staticmethod
    def _confidence(proba: np.ndarray, cset: List[int], rule_esi: ESILevel,
                    learned_esi: ESILevel, ctx: PatientContext, contradiction: bool) -> float:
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

    def _route(self, base_esi: ESILevel, confidence: float, cset: List[int],
               proba: np.ndarray, contradiction: bool, ctx: PatientContext) -> Tuple[ESILevel, bool, Optional[str]]:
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
            reasons.append("insufficient observations")

        if target < base:
            target = max(target, int(ESCALATION_FLOOR))
        target = min(target, base)

        final = ESILevel(int(np.clip(target, 1, 5)))
        escalated = int(final) < base
        return final, escalated, "; ".join(reasons) if reasons else None

    @staticmethod
    def _contributions(features: Dict[str, float], sev: Dict[str, float],
                       nlp: Dict[str, Any], trace: Dict[str, str]) -> Dict[str, float]:
        contrib = {f"vital:{k}": round(v, 3) for k, v in sev.items() if v > 0.05}
        for flag in nlp.get("red_flags", []):
            contrib[f"redflag:{flag}"] = 1.0
        for rule in trace:
            contrib[f"rule:{rule}"] = 1.0
        if features.get("completeness", 1.0) < 1.0:
            contrib["data:incomplete"] = round(1 - features["completeness"], 2)
        return dict(sorted(contrib.items(), key=lambda kv: -kv[1])[:8])

    def score(self, payload: Dict[str, Any]) -> TriageResult:
        t0 = time.perf_counter()
        ctx = parse_payload(payload)
        agg, sev = score_vitals(ctx.vitals, ctx.age_band)
        nlp = self.extractor.extract(ctx.chief_complaint)
        contradiction, contra_why = detect_contradiction(nlp, agg, sev)
        rule_esi, trace = rule_layer(ctx, agg, sev, nlp, contradiction)
        features = build_features(ctx, nlp)
        learned_esi, proba, cset = self._learned(features)

        base_esi = ESILevel(min(int(rule_esi), int(learned_esi)))
        confidence = self._confidence(proba, cset, rule_esi, learned_esi, ctx, contradiction)
        final_esi, escalated, reason = self._route(base_esi, confidence, cset, proba, contradiction, ctx)

        if self.conformal is None:
            cset = [int(final_esi)]

        parts = [f"Rule layer: ESI-{int(rule_esi)}", f"model: ESI-{int(learned_esi)}", f"combined: ESI-{int(final_esi)}"]
        if trace:
            parts.append("triggered: " + ", ".join(f"{k}({v})" for k, v in trace.items()))
        if contradiction:
            parts.append(f"CONTRADICTION: {contra_why}")
        if ctx.dq.dropped_channels:
            parts.append("dropped: " + ", ".join(f"{k} [{v}]" for k, v in ctx.dq.dropped_channels.items()))
        if escalated and reason:
            parts.append(f"ESCALATED ({reason})")

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return TriageResult(
            encounter_id=ctx.encounter_id, patient_id=ctx.patient_id, esi_level=final_esi,
            confidence=confidence, conformal_set=cset, rule_layer_esi=rule_esi,
            learned_layer_esi=learned_esi, predicted_resources=features["predicted_resources"],
            contradiction_flag=contradiction, escalated=escalated, escalation_reason=reason,
            rationale=" | ".join(parts), feature_contributions=self._contributions(features, sev, nlp, trace),
            data_quality=ctx.dq, latency_ms=latency_ms,
        )


# ===========================================================================
# BLOCK 10 - Evaluation Metrics
# ===========================================================================

def triage_metrics(y_true_: np.ndarray, y_pred: np.ndarray,
                   critical_outcome: Optional[np.ndarray] = None,
                   latencies: Optional[np.ndarray] = None) -> Dict[str, float]:
    y_true_, y_pred = np.asarray(y_true_), np.asarray(y_pred)
    exact = float(np.mean(y_true_ == y_pred))
    one_off = float(np.mean(np.abs(y_true_ - y_pred) <= 1))
    under_rate = float(np.mean(y_true_ < y_pred))
    over_rate = float(np.mean(y_true_ > y_pred))
    crit_mask = y_true_ <= 2
    cut = float(np.mean(y_pred[crit_mask] >= 3)) if crit_mask.sum() > 0 else 0.0
    acute_sens = float(np.mean(y_pred[crit_mask] <= 2)) if crit_mask.sum() > 0 else 1.0
    costs = np.array([COST_MATRIX[t - 1, p - 1] for t, p in zip(y_true_, y_pred)])
    mean_cost = float(np.mean(costs))
    kappa = float(cohen_kappa_score(y_true_, y_pred, weights="quadratic"))

    out = {
        "exact_acc": exact, "within_1_level": one_off, "under_triage_rate": under_rate,
        "over_triage_rate": over_rate, "critical_under_triage": cut, "acute_sensitivity": acute_sens,
        "mean_asymmetric_cost": mean_cost, "quadratic_kappa": kappa,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies is not None and len(latencies) else 0.0,
    }
    if critical_outcome is not None:
        crit = np.asarray(critical_outcome)
        pred_acute = (y_pred <= 2).astype(int)
        out["crit_outcome_recall"] = float(np.mean(pred_acute[crit == 1])) if (crit == 1).sum() > 0 else 1.0
    return out


# ===========================================================================
# BLOCK 11 - Subgroup Safety Audit
# ===========================================================================

def subgroup_audit(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, y_nurse: np.ndarray) -> pd.DataFrame:
    y_true, y_pred, y_nurse = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_nurse)
    slices = [
        ("Overall cohort", np.ones(len(df), dtype=bool)),
        ("Paediatric (<18y)", df["age_years"].to_numpy() < 18),
        ("Adult (18-64y)", (df["age_years"].to_numpy() >= 18) & (df["age_years"].to_numpy() < 65)),
        ("Geriatric (65+y)", df["age_years"].to_numpy() >= 65),
        ("Walk-in arrival", df["arrival_mode"].to_numpy() == "walk_in"),
        ("Ambulance arrival", df["arrival_mode"].to_numpy() == "ambulance"),
        ("Stoic ('mild' report)", df["chief_complaint"].str.contains("mild", case=False).to_numpy()),
        ("Zero prior history", df["prior_visits"].apply(lambda v: len(v) == 0).to_numpy()),
    ]
    rows = []
    for label, mask in slices:
        n = int(mask.sum())
        if n == 0:
            continue
        t_slice, p_slice, nr_slice = y_true[mask], y_pred[mask], y_nurse[mask]
        under_nurse = float(np.mean(t_slice < nr_slice))
        under_model = float(np.mean(t_slice < p_slice))
        crit_mask = t_slice <= 2
        cut_nurse = float(np.mean(nr_slice[crit_mask] >= 3)) if crit_mask.sum() > 0 else 0.0
        cut_model = float(np.mean(p_slice[crit_mask] >= 3)) if crit_mask.sum() > 0 else 0.0
        rows.append({
            "Subgroup Slice": label, "N": n, "Nurse Under-Triage": f"{under_nurse:.1%}",
            "Model Under-Triage": f"{under_model:.1%}", "Nurse CUT (ESI 1/2)": f"{cut_nurse:.1%}",
            "Model CUT (ESI 1/2)": f"{cut_model:.1%}", "CUT Reduction": f"{(cut_nurse - cut_model):.1%}",
        })
    return pd.DataFrame(rows).set_index("Subgroup Slice")


# ===========================================================================
# BLOCK 12 - Waiting Queue Manager & Surge Simulation
# ===========================================================================

@dataclass(order=True)
class QueueEntry:
    sort_key: tuple
    encounter_id: str = field(compare=False)
    patient_id: str = field(compare=False)
    esi: int = field(compare=False)
    arrived_at: datetime = field(compare=False)
    last_reassessed: datetime = field(compare=False)
    escalations: List[str] = field(default_factory=list, compare=False)
    result: Optional[TriageResult] = field(default=None, compare=False)
    in_treatment: bool = field(default=False, compare=False)
    breach_count: int = field(default=0, compare=False)


class QueueManager:
    def __init__(self, engine: TriageInferenceEngine, audit_sink: Optional[Callable] = None):
        self.engine = engine
        self.audit_sink = audit_sink
        self.heap: List[QueueEntry] = []
        self.entries: Dict[str, QueueEntry] = {}
        self.events: List[Dict[str, Any]] = []

    @staticmethod
    def _key(esi: int, arrived_at: datetime) -> tuple:
        return (esi, arrived_at.timestamp())

    def admit(self, payload: Dict[str, Any], now: Optional[datetime] = None) -> TriageResult:
        now = now or datetime.now(timezone.utc)
        result = self.engine.score(payload)
        entry = QueueEntry(
            sort_key=self._key(int(result.esi_level), now), encounter_id=result.encounter_id,
            patient_id=result.patient_id, esi=int(result.esi_level), arrived_at=now,
            last_reassessed=now, escalations=[], result=result,
        )
        heapq.heappush(self.heap, entry)
        self.entries[result.encounter_id] = entry
        if self.audit_sink:
            self.audit_sink("TRIAGE_SCORED", result.to_row())
        return result

    def _reprioritise(self, entry: QueueEntry, new_esi: int, reason: str, now: datetime) -> None:
        old = entry.esi
        entry.esi = new_esi
        entry.sort_key = self._key(new_esi, entry.arrived_at)
        entry.escalations.append(reason)
        heapq.heapify(self.heap)
        ev = {"encounter_id": entry.encounter_id, "patient_id": entry.patient_id,
              "from_esi": old, "to_esi": new_esi, "reason": reason, "at": now.isoformat()}
        self.events.append(ev)
        if self.audit_sink:
            self.audit_sink("QUEUE_ESCALATION", ev)

    def serve(self, now: datetime, capacity: int) -> int:
        served = 0
        waiting = sorted([e for e in self.entries.values() if not e.in_treatment], key=lambda e: e.sort_key)
        for entry in waiting[:capacity]:
            entry.in_treatment = True
            served += 1
            if self.audit_sink:
                self.audit_sink("TREATMENT_STARTED", {
                    "patient_id": entry.patient_id, "esi": entry.esi,
                    "waited_min": round((now - entry.arrived_at).total_seconds() / 60, 1)
                })
        return served

    def check_wait_breaches(self, now: datetime) -> List[Dict[str, Any]]:
        breaches = []
        for entry in list(self.entries.values()):
            if entry.in_treatment:
                continue
            waited = (now - entry.arrived_at).total_seconds() / 60
            limit = SAFE_WAIT_MINUTES[ESILevel(entry.esi)]
            if waited <= limit:
                continue
            entry.breach_count += 1
            if entry.breach_count == 1 and entry.esi > int(ESCALATION_FLOOR):
                self._reprioritise(entry, entry.esi - 1, f"wait-time breach: {waited:.0f} > {limit} min", now)
            breaches.append({"patient_id": entry.patient_id, "waited_min": round(waited, 1), "esi": entry.esi})
        return breaches


def run_shift(engine: TriageInferenceEngine, n_patients: int, hours: float, surge: bool, seed: int,
              audit_sink: Optional[Callable] = None, beds: int = 8, mean_treatment_min: float = 55.0) -> Dict[str, Any]:
    qm = QueueManager(engine, audit_sink=audit_sink)
    arrivals = generate_cohort(n_patients, seed=seed, surge=surge)
    t0 = datetime(2026, 8, 21, 8, 0, tzinfo=timezone.utc)
    gap = timedelta(minutes=(hours * 60) / max(n_patients, 1))
    latencies = []
    slots_per_check = max(1, int(beds * (gap.total_seconds() / 60) * 5 / mean_treatment_min))

    for i, rec in enumerate(arrivals.to_dict("records")):
        now = t0 + gap * i
        r = qm.admit(rec, now=now)
        latencies.append(r.latency_ms)
        if i % 5 == 0:
            qm.serve(now, capacity=slots_per_check)
            qm.check_wait_breaches(now)

    t_end = t0 + timedelta(hours=hours)
    qm.check_wait_breaches(t_end)
    entries = list(qm.entries.values())
    waits = [(t_end - e.arrived_at).total_seconds() / 60 for e in entries if not e.in_treatment]
    escalated_count = sum(1 for e in entries if e.escalations)

    return {
        "surge": surge, "n_patients": n_patients, "shift_hours": hours, "still_waiting": len(waits),
        "mean_wait_min": float(np.mean(waits)) if waits else 0.0,
        "max_wait_min": float(np.max(waits)) if waits else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "queue_escalations": escalated_count,
    }


# ===========================================================================
# BLOCK 13 - Tamper-Evident Audit Trail & Clinician Override
# ===========================================================================

class AuditTrail:
    def __init__(self, actor_system: str = MODEL_VERSION):
        self.actor_system = actor_system
        self.entries: List[Dict[str, Any]] = []
        self.prev_hash: str = "GENESIS_BLOCK_00000000000000000000000000000000"

    @staticmethod
    def _canonical(obj: Any) -> str:
        return json.dumps(obj, sort_keys=True, default=str)

    def append(self, event_type: str, payload: Dict[str, Any], actor_id: str = "SYSTEM", actor_role: str = "ALGORITHM") -> str:
        rec = {
            "seq": len(self.entries), "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type, "actor_id": actor_id, "actor_role": actor_role,
            "actor_system": self.actor_system, "prev_hash": self.prev_hash, "payload": payload,
        }
        entry_hash = hashlib.sha256(self._canonical(rec).encode("utf-8")).hexdigest()
        rec["hash"] = entry_hash
        self.entries.append(rec)
        self.prev_hash = entry_hash
        return entry_hash

    def verify(self) -> Tuple[bool, Optional[int]]:
        expected_prev = "GENESIS_BLOCK_00000000000000000000000000000000"
        for i, entry in enumerate(self.entries):
            if entry["prev_hash"] != expected_prev:
                return False, i
            copy = {k: v for k, v in entry.items() if k != "hash"}
            recomputed = hashlib.sha256(self._canonical(copy).encode("utf-8")).hexdigest()
            if recomputed != entry["hash"]:
                return False, i
            expected_prev = entry["hash"]
        return True, None


def record_override(audit: AuditTrail, result: TriageResult, new_esi: int,
                    clinician_id: str, clinician_role: str, rationale: str,
                    clinical_justification_category: str = "CLINICAL_GESTALT") -> Dict[str, Any]:
    if not (1 <= new_esi <= 5):
        raise ValueError(f"new_esi must be 1-5, got {new_esi}")
    if not rationale or len(rationale.strip()) < 8:
        raise ValueError("A documented clinical rationale of >= 8 characters is legally required for an override.")
    ev = {
        "encounter_id": result.encounter_id, "patient_id": result.patient_id,
        "model_esi": int(result.esi_level), "override_esi": new_esi,
        "direction": "ESCALATION" if new_esi < int(result.esi_level) else "DE_ESCALATION",
        "clinician_id": clinician_id, "clinician_role": clinician_role,
        "rationale": rationale.strip(), "category": clinical_justification_category,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    audit_hash = audit.append("CLINICIAN_OVERRIDE", ev, actor_id=clinician_id, actor_role=clinician_role)
    ev["audit_hash"] = audit_hash
    return ev


# ===========================================================================
# BLOCK 14 & 15 - MIMIC Connector & Limitations
# ===========================================================================

GAP_ANALYSIS = pd.DataFrame([
    {"severity": "CRITICAL", "gap": "Dynamic deterioration is modeled with static re-scoring",
     "detail": "QueueManager re-evaluates acuity when new vitals arrive, but real deterioration requires temporal trend models."},
    {"severity": "HIGH", "gap": "Complex clinical negation & syntax scope",
     "detail": "Keyword ontology handles common negation ('denies chest pain'), but complex clinical narratives require medspaCy."},
    {"severity": "HIGH", "gap": "Under simulated 3x surge, queue escalations can compound",
     "detail": "Enforce bounded single-step escalation with a hard floor of ESI-2 rather than unbounded cascades."},
])


# ===========================================================================
# BLOCK 16 - Main Entry Point & Demonstration Execution
# ===========================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🏥 PatientTriage.ai - Single File Monolith Runner")
    print("   Accenture Innovation Challenge 2026 | Problem Track 2")
    print("=" * 80)

    print("\n[BLOCK 1] Physiological Reference Bounds by Age Band:")
    print(vital_reference_table().to_string())

    print("\n[BLOCK 6] Generating Synthetic Patient Cohort (N=4,000)...")
    cohort = generate_cohort(4000, seed=RANDOM_SEED)
    cohort["corrected_esi"] = cohort.apply(outcome_corrected_label, axis=1)

    print("\n[BLOCK 7] Featurizing & Training Acuity Classifier...")
    extractor = ClinicalNLPExtractor()
    X, _ = featurize_frame(cohort, extractor)
    y_corr = cohort["corrected_esi"].to_numpy()
    y_true = cohort["true_esi"].to_numpy()
    y_nurse = cohort["nurse_esi"].to_numpy()

    idx_tr, idx_te = train_test_split(np.arange(len(cohort)), test_size=0.30, random_state=RANDOM_SEED, stratify=y_true)
    idx_tr, idx_cal = train_test_split(idx_tr, test_size=0.35, random_state=RANDOM_SEED, stratify=y_true[idx_tr])
    idx_iso, idx_conf = train_test_split(idx_cal, test_size=0.5, random_state=RANDOM_SEED, stratify=y_corr[idx_cal])

    model = fit_model(X[idx_tr], y_corr[idx_tr], acuity_weighting=True)

    print("\n[BLOCK 8] Vector Isotonic Calibration & Conformal Prediction Quantiles...")
    calibrator = VectorCalibrator().fit(model.predict_proba(X[idx_iso]), y_corr[idx_iso])
    conformal = OrdinalConformal(alpha=CONFORMAL_ALPHA).fit(
        calibrator.transform(model.predict_proba(X[idx_conf])), y_corr[idx_conf]
    )

    print("\n[BLOCK 9] Initializing End-to-End TriageInferenceEngine...")
    engine = TriageInferenceEngine(model=model, calibrator=calibrator, conformal=conformal, extractor=extractor)

    print("\nEvaluating Standardized Benchmark Edge Cases:")
    for ec in EDGE_CASES:
        res = engine.score(ec)
        print(f"  • {ec['case'][:34]:34s} -> Expected: ESI-{ec['expected_esi']} | Assigned: ESI-{int(res.esi_level)} | Conf: {res.confidence:.0%}")

    print("\n[BLOCK 10] Comparative Evaluation Matrix on Test Set:")
    raw_te_p = model.predict_proba(X[idx_te])
    cal_te_p = calibrator.transform(raw_te_p)
    preds_bayes = bayes_decision(cal_te_p, COST_MATRIX)

    metrics_model = triage_metrics(y_true[idx_te], preds_bayes, critical_outcome=cohort.iloc[idx_te]["critical_intervention"])
    metrics_nurse = triage_metrics(y_true[idx_te], y_nurse[idx_te], critical_outcome=cohort.iloc[idx_te]["critical_intervention"])

    print(f"  • Human Nurse Baseline:       Exact Acc: {metrics_nurse['exact_acc']:.1%} | CUT: {metrics_nurse['critical_under_triage']:.1%} | Asym Cost: {metrics_nurse['mean_asymmetric_cost']:.2f}")
    print(f"  • PatientTriage.ai:           Exact Acc: {metrics_model['exact_acc']:.1%} | CUT: {metrics_model['critical_under_triage']:.1%} | Asym Cost: {metrics_model['mean_asymmetric_cost']:.2f}")

    print("\n[BLOCK 11] Demographic Fairness Audit:")
    print(subgroup_audit(cohort.iloc[idx_te], y_true[idx_te], preds_bayes, y_nurse[idx_te]).to_string())

    print("\n[BLOCK 12] Shift Queue Simulation (Normal vs 3x Surge):")
    audit = AuditTrail()
    s_norm = run_shift(engine, 60, 8.0, False, 42, audit.append)
    s_surge = run_shift(engine, 180, 8.0, True, 42, audit.append)
    print(f"  • Normal Shift: {s_norm['n_patients']} arrivals | Mean Wait: {s_norm['mean_wait_min']:.1f}m | Escalations: {s_norm['queue_escalations']}")
    print(f"  • Surge Shift:  {s_surge['n_patients']} arrivals | Mean Wait: {s_surge['mean_wait_min']:.1f}m | Escalations: {s_surge['queue_escalations']}")

    print("\n[BLOCK 13] Clinician Override & Audit Verification:")
    r0 = engine.score(EDGE_CASES[0])
    record_override(audit, r0, 1, "DR-SMITH", "MD", "Signs of occult decompensation", "CLINICAL_GESTALT")
    valid, seq = audit.verify()
    print(f"  • Audit Verification: {'✓ VALID SHA-256 HASH CHAIN' if valid else f'✗ CORRUPTED at seq {seq}'}")

    print("\n✓ Monolith execution finished successfully.")
