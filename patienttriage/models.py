"""
Block 2: Data Models & Fail-Degraded Validation
===============================================
Encapsulates all patient encounter data, data quality diagnostics, and triage results.
Implements defensive ingestion: only unidentifiable records are rejected, corrupted
or missing sensor data degrades gracefully with explicit audit flags.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .age_bands import (
    AgeBand,
    ESILevel,
    MODEL_VERSION,
    SENSOR_PLAUSIBLE_BOUNDS,
    resolve_age_band,
)


class TriageEngineError(Exception):
    """Base exception for all triage engine failures."""


class MalformedPayloadError(TriageEngineError):
    """Raised ONLY when an encounter payload cannot be parsed into a minimal PatientContext."""


@dataclass
class VitalSigns:
    """Objective vital sign measurements for one observation event."""
    heart_rate: Optional[float] = None
    resp_rate: Optional[float] = None
    sbp: Optional[float] = None
    dbp: Optional[float] = None
    spo2: Optional[float] = None
    temp_c: Optional[float] = None
    gcs: Optional[int] = None            # Glasgow Coma Scale 3-15
    pain_score: Optional[float] = None   # Numerical Rating Scale 0-10
    captured_at: Optional[datetime] = None

    CORE = ("heart_rate", "resp_rate", "sbp", "spo2", "temp_c")

    def present_core(self) -> List[str]:
        """Return list of non-None core vital signs."""
        return [k for k in self.CORE if getattr(self, k) is not None]


@dataclass
class DataQualityReport:
    """Carried alongside every assessment to record data degradation."""
    dropped_channels: Dict[str, str] = field(default_factory=dict)   # channel -> reason
    missing_core: List[str] = field(default_factory=list)
    stale_vitals_minutes: Optional[float] = None
    timestamp_warnings: List[str] = field(default_factory=list)
    assumed_contemporaneous: bool = False
    completeness: float = 1.0            # Ratio of valid core vitals present (0.0 - 1.0)

    @property
    def degraded(self) -> bool:
        """True if any sensor data was dropped, missing, or warned."""
        return bool(self.dropped_channels or self.missing_core or self.timestamp_warnings)


@dataclass
class PatientContext:
    """Comprehensive intake context for an Emergency Department encounter."""
    patient_id: str
    age_years: float
    chief_complaint: str
    vitals: VitalSigns
    sex: Optional[str] = None
    arrival_mode: str = "walk_in"          # walk_in | ambulance | police | transfer
    prior_visits: List[Dict[str, Any]] = field(default_factory=list)
    comorbidities: List[str] = field(default_factory=list)
    immunocompromised: bool = False
    pregnant: bool = False
    encounter_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    intake_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    dq: DataQualityReport = field(default_factory=DataQualityReport)

    @property
    def has_history(self) -> bool:
        """True if patient has recorded prior visits or medical history."""
        return len(self.prior_visits) > 0

    @property
    def age_band(self) -> AgeBand:
        """Resolve physiological age band from continuous age."""
        return resolve_age_band(self.age_years)


@dataclass
class TriageResult:
    """Final, explainable, auditable triage assessment output."""
    encounter_id: str
    patient_id: str
    esi_level: ESILevel
    confidence: float
    conformal_set: List[int]                 # ESI levels plausible at 1 - alpha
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
    calibrated_proba: Optional[List[float]] = None
    model_version: str = MODEL_VERSION
    scored_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def needs_review(self) -> bool:
        """Flag indicating clinical review is required due to alerts or degraded inputs."""
        return bool(self.escalation_reason) or self.contradiction_flag or self.data_quality.degraded

    def to_row(self) -> Dict[str, Any]:
        """Serialize key metrics to a flat dictionary."""
        return {
            "encounter_id": self.encounter_id,
            "patient_id": self.patient_id,
            "esi": int(self.esi_level),
            "confidence": round(self.confidence, 3),
            "conformal_set": self.conformal_set,
            "rule_esi": int(self.rule_layer_esi),
            "learned_esi": int(self.learned_layer_esi),
            "resources": round(self.predicted_resources, 2),
            "contradiction": self.contradiction_flag,
            "escalated": self.escalated,
            "needs_review": self.needs_review,
            "escalation_reason": self.escalation_reason,
            "degraded_data": self.data_quality.degraded,
            "completeness": round(self.data_quality.completeness, 2),
            "latency_ms": round(self.latency_ms, 2),
        }


def _coerce_float(value: Any, field_name: str, dq: DataQualityReport) -> Optional[float]:
    """Coerce value to float; if invalid or unparseable, record dropped channel."""
    if value is None or value == "":
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        dq.dropped_channels[field_name] = f"unparseable numeric value {value!r} dropped"
        return None
    if not math.isfinite(f):
        dq.dropped_channels[field_name] = f"non-finite numeric value {value!r} dropped"
        return None
    return f


def _coerce_timestamp(value: Any, field_name: str, dq: DataQualityReport) -> Optional[datetime]:
    """Coerce string or datetime object to UTC-aware datetime."""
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
    """Validate vital sign readings against physical plausibility bounds."""
    for field_name, (lo, hi) in SENSOR_PLAUSIBLE_BOUNDS.items():
        v = getattr(vitals, field_name, None)
        if v is not None and not (lo <= v <= hi):
            dq.dropped_channels[field_name] = (
                f"implausible value {v} outside physiological bound [{lo}, {hi}]"
            )
            setattr(vitals, field_name, None)

    # Blood pressure cuff cross-validation: SBP must exceed DBP
    if vitals.sbp is not None and vitals.dbp is not None and vitals.dbp >= vitals.sbp:
        dq.dropped_channels["bp_cuff"] = (
            f"diastolic BP ({vitals.dbp}) >= systolic BP ({vitals.sbp}); dropping DBP"
        )
        vitals.dbp = None

    present = vitals.present_core()
    dq.missing_core = [k for k in VitalSigns.CORE if k not in present]
    dq.completeness = len(present) / len(VitalSigns.CORE)
    return vitals


def validate_timestamps(
    ctx: PatientContext,
    max_staleness_min: float = 60.0,
    skew_tolerance_s: float = 120.0
) -> None:
    """Validate observation staleness and check against intake timestamp."""
    v_ts = ctx.vitals.captured_at
    if v_ts is None:
        ctx.dq.assumed_contemporaneous = True
        return
    delta_s = (ctx.intake_timestamp - v_ts).total_seconds()
    if delta_s < -skew_tolerance_s:
        ctx.dq.timestamp_warnings.append(
            f"vitals timestamped {abs(delta_s)/60:.1f} min AFTER intake (clock skew)"
        )
    age_min = max(delta_s, 0.0) / 60.0
    ctx.dq.stale_vitals_minutes = age_min
    if age_min > max_staleness_min:
        ctx.dq.timestamp_warnings.append(
            f"vitals are {age_min:.0f} min old (> {max_staleness_min:.0f} min); re-check required"
        )


def parse_payload(payload: Dict[str, Any]) -> PatientContext:
    """Parse raw dictionary payload into validated PatientContext."""
    if not isinstance(payload, dict):
        raise MalformedPayloadError(f"payload must be a dictionary, got {type(payload).__name__}")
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
        dq.dropped_channels["vitals"] = "vitals block was not an object"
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
        patient_id=str(payload["patient_id"]),
        age_years=age,
        chief_complaint=cc,
        vitals=vitals,
        sex=payload.get("sex"),
        arrival_mode=str(payload.get("arrival_mode", "walk_in")),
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
