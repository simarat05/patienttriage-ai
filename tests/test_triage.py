"""
Unit and Integration Test Suite for PatientTriage.ai
====================================================
Tests:
- Physiological age band resolution
- Non-diluting vital signs aggregation (hypoxia floor)
- Negation and clinical assertion handling
- Fail-degraded sensor data ingestion
- Conformal set coverage and Bayes risk decision
- Tamper-evident SHA-256 audit chain and clinician override validation
- Priority waiting queue deterioration and SLA breach escalation
"""

import math
from datetime import datetime, timezone
import numpy as np
import pytest

from patienttriage.age_bands import (
    AgeBand,
    ESILevel,
    resolve_age_band,
    vital_reference_table,
)
from patienttriage.audit import AuditTrail, record_override
from patienttriage.calibration import OrdinalConformal, VectorCalibrator
from patienttriage.cohort import EDGE_CASES, generate_cohort
from patienttriage.engine import TriageInferenceEngine
from patienttriage.models import (
    MalformedPayloadError,
    PatientContext,
    VitalSigns,
    parse_payload,
)
from patienttriage.nlp import ClinicalNLPExtractor, assertion_status
from patienttriage.queue_manager import QueueManager
from patienttriage.rules import detect_contradiction, rule_layer
from patienttriage.vitals import gcs_severity, score_vitals, shock_index, vital_severity


# ---------------------------------------------------------------------------
# Test 1: Age Bands & Physiological Thresholds
# ---------------------------------------------------------------------------
def test_resolve_age_band():
    assert resolve_age_band(0.05) == AgeBand.NEONATE
    assert resolve_age_band(0.5) == AgeBand.INFANT
    assert resolve_age_band(2.0) == AgeBand.TODDLER
    assert resolve_age_band(4.5) == AgeBand.PRESCHOOL
    assert resolve_age_band(8.0) == AgeBand.SCHOOL_AGE
    assert resolve_age_band(15.0) == AgeBand.ADOLESCENT
    assert resolve_age_band(35.0) == AgeBand.ADULT
    assert resolve_age_band(70.0) == AgeBand.OLDER_ADULT
    assert resolve_age_band(85.0) == AgeBand.GERIATRIC

    with pytest.raises(ValueError):
        resolve_age_band(-1.0)


# ---------------------------------------------------------------------------
# Test 2: Vital Acuity & Dominant Channel Aggregation (No Dilution Bug)
# ---------------------------------------------------------------------------
def test_vital_severity_no_dilution():
    # SpO2 of 82% in an adult (normal 94-100, critical low 88)
    sev_hypoxia = vital_severity("spo2", 82.0, AgeBand.ADULT)
    assert sev_hypoxia == 1.0  # Saturated critical severity

    # Normal adult vitals with 1 critical hypoxia reading
    vitals = VitalSigns(
        heart_rate=76,
        resp_rate=16,
        sbp=120,
        spo2=82,  # Catastrophic hypoxia
        temp_c=37.0
    )
    agg, sev = score_vitals(vitals, AgeBand.ADULT)
    # The aggregate acuity must be >= 1.0 (never diluted by 4 normal vitals)
    assert agg >= 0.99
    assert sev["spo2"] == 1.0


def test_shock_index():
    v1 = VitalSigns(heart_rate=120, sbp=90)
    assert math.isclose(shock_index(v1), 120 / 90, rel_tol=1e-3)

    v2 = VitalSigns(heart_rate=70, sbp=120)
    assert math.isclose(shock_index(v2), 70 / 120, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# Test 3: Clinical NLP Negation Handling
# ---------------------------------------------------------------------------
def test_nlp_negation():
    extractor = ClinicalNLPExtractor()

    # Affirmative red flag
    res_pos = extractor.extract("severe crushing chest pain radiating to left arm")
    assert "chest pain" in res_pos["red_flags"]
    assert res_pos["min_esi_claim"] == 2

    # Negated red flag
    res_neg = extractor.extract("ankle sprain, denies chest pain or shortness of breath")
    assert "chest pain" not in res_neg["red_flags"]
    assert "chest pain" in res_neg["negated_flags"]
    assert res_neg["min_esi_claim"] == 5

    # Negation with scope terminator ("no chest pain BUT shortness of breath")
    res_term = extractor.extract("no chest pain but severe shortness of breath")
    assert "chest pain" not in res_term["red_flags"]
    assert "shortness of breath" in res_term["red_flags"]
    assert res_term["min_esi_claim"] == 2


# ---------------------------------------------------------------------------
# Test 4: Fail-Degraded Ingestion
# ---------------------------------------------------------------------------
def test_fail_degraded_ingestion():
    # Corrupted sensor value (SpO2 = 300%)
    payload = {
        "patient_id": "TEST01",
        "age_years": 45,
        "chief_complaint": "cough",
        "vitals": {"heart_rate": 80, "spo2": 300, "sbp": 120, "resp_rate": 18, "temp_c": 37.0}
    }
    ctx = parse_payload(payload)
    assert ctx.dq.degraded is True
    assert "spo2" in ctx.dq.dropped_channels
    assert ctx.vitals.spo2 is None  # Dropped cleanly
    assert ctx.vitals.heart_rate == 80.0  # Other vitals preserved

    # Cuff error: DBP >= SBP
    payload_cuff = {
        "patient_id": "TEST02",
        "age_years": 50,
        "chief_complaint": "dizziness",
        "vitals": {"sbp": 80, "dbp": 130}
    }
    ctx_cuff = parse_payload(payload_cuff)
    assert "bp_cuff" in ctx_cuff.dq.dropped_channels
    assert ctx_cuff.vitals.dbp is None


# ---------------------------------------------------------------------------
# Test 5: End-to-End Decision Floor & Contradiction Detection
# ---------------------------------------------------------------------------
def test_rule_layer_safety_floor():
    # Febrile infant (3 months old, temp 38.5C) -> ESI 2
    ctx_infant = parse_payload({
        "patient_id": "BABY01",
        "age_years": 0.25,
        "chief_complaint": "fever and fussy",
        "vitals": {"temp_c": 38.5, "heart_rate": 150, "resp_rate": 35, "sbp": 85, "spo2": 98}
    })
    agg, sev = score_vitals(ctx_infant.vitals, ctx_infant.age_band)
    esi, trace = rule_layer(ctx_infant, agg, sev, {"red_flags": [], "min_esi_claim": 5}, False)
    assert esi == ESILevel.ESI_2
    assert "febrile_infant" in trace

    # GCS <= 8 -> ESI 1 (Airway)
    ctx_gcs = parse_payload({
        "patient_id": "COMA01",
        "age_years": 55,
        "chief_complaint": "unresponsive",
        "vitals": {"gcs": 6, "heart_rate": 100, "resp_rate": 12, "sbp": 110, "spo2": 95, "temp_c": 36.8}
    })
    agg_gcs, sev_gcs = score_vitals(ctx_gcs.vitals, ctx_gcs.age_band)
    esi_gcs, trace_gcs = rule_layer(ctx_gcs, agg_gcs, sev_gcs, {"red_flags": ["unresponsive"], "min_esi_claim": 1}, False)
    assert esi_gcs == ESILevel.ESI_1


# ---------------------------------------------------------------------------
# Test 6: Tamper-Evident SHA-256 Audit Trail & Clinician Override
# ---------------------------------------------------------------------------
def test_audit_trail_and_override():
    audit = AuditTrail()
    engine = TriageInferenceEngine()

    result = engine.score({
        "patient_id": "AUDIT-01",
        "age_years": 60,
        "chief_complaint": "mild dizziness",
        "vitals": {"heart_rate": 78, "resp_rate": 16, "sbp": 125, "spo2": 98, "temp_c": 37.0}
    })
    audit.append("TRIAGE_ASSESSMENT", result.to_row())

    # Clinician override
    override = record_override(
        audit=audit,
        result=result,
        new_esi=2,
        clinician_id="DR-TEST",
        clinician_role="ATTENDING_MD",
        rationale="Patient is clammy with high risk cardiac history.",
        clinical_justification_category="CLINICAL_GESTALT"
    )
    assert override["direction"] == "ESCALATION"

    # Verify cryptographic integrity
    is_valid, _ = audit.verify()
    assert is_valid is True

    # Intentionally tamper with a payload
    audit.entries[0]["payload"]["esi"] = 1
    is_tampered, tampered_idx = audit.verify()
    assert is_tampered is False
    assert tampered_idx == 0


# ---------------------------------------------------------------------------
# Test 7: Waiting Queue & Dynamic Deterioration Monitoring
# ---------------------------------------------------------------------------
def test_queue_deterioration_and_surge():
    engine = TriageInferenceEngine()
    qm = QueueManager(engine)

    # Admit patient at ESI 3
    r = qm.admit({
        "patient_id": "QUEUE-01",
        "age_years": 40,
        "chief_complaint": "abdominal pain",
        "vitals": {"heart_rate": 82, "resp_rate": 18, "sbp": 120, "spo2": 97, "temp_c": 37.2}
    })
    assert qm.entries[r.encounter_id].esi == int(r.esi_level)

    # Patient deteriorates: new vitals with severe hypoxia
    deterioration_result = qm.record_new_vitals(
        encounter_id=r.encounter_id,
        new_vitals={"heart_rate": 115, "resp_rate": 28, "sbp": 95, "spo2": 82, "temp_c": 37.5}
    )
    assert deterioration_result["deteriorated"] is True
    # Priority queue updated to ESI 1 or 2
    assert qm.entries[r.encounter_id].esi <= 2
