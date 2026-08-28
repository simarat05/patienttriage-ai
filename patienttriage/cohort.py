"""
Block 6: Synthetic Patient Cohort Generator & MIMIC Schema Mapping
==================================================================
Generates realistic, calibrated synthetic cohorts for training and validation.
Models latent clinical acuity, real-world human nurse labeling biases,
sensor faults, missingness, and objective outcomes (ICU admission, critical intervention).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from .age_bands import (
    AgeBand,
    ESILevel,
    SENSOR_PLAUSIBLE_BOUNDS,
    VITAL_RANGES,
    resolve_age_band,
)
from .models import VitalSigns
from .nlp import SEVERITY_LEXICON

RANDOM_SEED = 20260821

# Published MIMIC-IV-ED triage distribution marginals
MIMIC_ACUITY_MIX: Dict[int, float] = {
    1: 0.015,
    2: 0.165,
    3: 0.570,
    4: 0.220,
    5: 0.030,
}

COMPLAINT_BANK: Dict[int, List[str]] = {
    1: [
        "unresponsive at home", "cardiac arrest in transit", "severe anaphylaxis after bee sting",
        "apnoea post seizure", "severe uncontrolled bleeding from thigh wound", "active seizure",
    ],
    2: [
        "crushing chest pain radiating to left arm", "severe shortness of breath, cannot speak in sentences",
        "stroke symptoms, facial droop and right-sided weakness", "sudden onset thunderclap headache",
        "suicidal with a concrete plan", "testicular pain, sudden onset",
        "vaginal bleeding at 30 weeks gestation", "syncope while standing", "fever in 2-month-old infant",
    ],
    3: [
        "moderate abdominal pain for two days", "flank pain and dysuria, fever", "asthma flare, wheeze",
        "closed wrist deformity after fall", "vomiting and diarrhoea, unable to keep fluids down",
        "cellulitis of left lower leg, spreading erythema", "severe back pain without neurological signs",
    ],
    4: [
        "ankle sprain while running, weight-bearing difficult", "minor forearm laceration, bleeding controlled",
        "sore throat and earache for three days", "dysuria, no fever or back pain",
        "isolated rash on trunk, itchy, no systemic symptoms", "mild head injury, no loss of consciousness",
    ],
    5: [
        "suture removal from prior laceration", "dressing change for chronic ulcer",
        "medication refill request, stable", "minor scrape on knee, tetanus status check",
        "work medical clearance note requested",
    ],
}

# 20 Standardized Test Benchmarks matching Hackathon requirements
EDGE_CASES: List[Dict[str, Any]] = [
    {
        "case": "E01 geriatric occult shock, mild self-report",
        "expected_esi": 2,
        "patient_id": "EDGE01",
        "age_years": 72,
        "chief_complaint": "mild ankle pain after a fall",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 142, "resp_rate": 24, "sbp": 88, "spo2": 89, "temp_c": 37.1, "gcs": 15, "pain_score": 3},
        "prior_visits": [],
    },
    {
        "case": "E02 isolated hypoxia, everything else normal",
        "expected_esi": 1,
        "patient_id": "EDGE02",
        "age_years": 45,
        "chief_complaint": "feeling a bit breathless",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 78, "resp_rate": 18, "sbp": 122, "spo2": 82, "temp_c": 37.0, "gcs": 15},
    },
    {
        "case": "E03 febrile infant 38.5C (adult logic says routine)",
        "expected_esi": 2,
        "patient_id": "EDGE03",
        "age_years": 0.25,
        "chief_complaint": "fever and fussy",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 165, "resp_rate": 48, "sbp": 82, "spo2": 97, "temp_c": 38.5},
    },
    {
        "case": "E04 same fever, 75-year-old",
        "expected_esi": 3,
        "patient_id": "EDGE04",
        "age_years": 75,
        "chief_complaint": "fever and cough for a week",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 92, "resp_rate": 20, "sbp": 128, "spo2": 95, "temp_c": 38.5},
        "prior_visits": [{"visit_id": "v1", "esi": 3}],
    },
    {
        "case": "E05 zero-history walk-in, no vitals recorded",
        "expected_esi": 3,
        "patient_id": "EDGE05",
        "age_years": 38,
        "chief_complaint": "abdominal pain for two days",
        "arrival_mode": "walk_in",
        "vitals": {},
    },
    {
        "case": "E06 negated red flag (denies chest pain)",
        "expected_esi": 4,
        "patient_id": "EDGE06",
        "age_years": 29,
        "chief_complaint": "ankle sprain, denies chest pain or shortness of breath",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 76, "resp_rate": 16, "sbp": 118, "spo2": 99, "temp_c": 36.8, "pain_score": 4},
    },
    {
        "case": "E07 historical red flag (hx of seizure, refill)",
        "expected_esi": 5,
        "patient_id": "EDGE07",
        "age_years": 41,
        "chief_complaint": "history of seizure, here for medication refill",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 72, "resp_rate": 14, "sbp": 120, "spo2": 99, "temp_c": 36.9, "pain_score": 0},
        "prior_visits": [{"visit_id": "v1", "esi": 4}],
    },
    {
        "case": "E08 device fault: SpO2 reads 300",
        "expected_esi": 2,
        "patient_id": "EDGE08",
        "age_years": 60,
        "chief_complaint": "shortness of breath",
        "arrival_mode": "ambulance",
        "vitals": {"heart_rate": 108, "resp_rate": 26, "sbp": 132, "spo2": 300, "temp_c": 37.4},
    },
    {
        "case": "E09 ambiguous: severe report, normal vitals",
        "expected_esi": 2,
        "patient_id": "EDGE09",
        "age_years": 34,
        "chief_complaint": "worst headache of my life, sudden onset",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 80, "resp_rate": 16, "sbp": 126, "spo2": 99, "temp_c": 36.9, "pain_score": 10},
    },
    {
        "case": "E10 immunocompromised with modest fever",
        "expected_esi": 2,
        "patient_id": "EDGE10",
        "age_years": 58,
        "chief_complaint": "fever and feeling tired",
        "arrival_mode": "walk_in",
        "immunocompromised": True,
        "comorbidities": ["cancer"],
        "vitals": {"heart_rate": 98, "resp_rate": 18, "sbp": 116, "spo2": 96, "temp_c": 38.2},
        "prior_visits": [{"visit_id": "v1", "esi": 3}],
    },
    {
        "case": "E11 paediatric compensated shock (normal BP)",
        "expected_esi": 2,
        "patient_id": "EDGE11",
        "age_years": 4,
        "chief_complaint": "vomiting and diarrhoea since yesterday",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 178, "resp_rate": 34, "sbp": 92, "spo2": 96, "temp_c": 38.1, "gcs": 15},
    },
    {
        "case": "E12 true low acuity",
        "expected_esi": 5,
        "patient_id": "EDGE12",
        "age_years": 27,
        "chief_complaint": "suture removal",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 68, "resp_rate": 14, "sbp": 114, "spo2": 100, "temp_c": 36.7, "pain_score": 0},
    },
    {
        "case": "E13 GCS 7, airway threat",
        "expected_esi": 1,
        "patient_id": "EDGE13",
        "age_years": 52,
        "chief_complaint": "found down at home",
        "arrival_mode": "ambulance",
        "vitals": {"heart_rate": 110, "resp_rate": 10, "sbp": 100, "spo2": 91, "temp_c": 36.2, "gcs": 7},
    },
    {
        "case": "E14 psych: suicidal with plan, vitals normal",
        "expected_esi": 2,
        "patient_id": "EDGE14",
        "age_years": 22,
        "chief_complaint": "suicidal thoughts with a plan",
        "arrival_mode": "police",
        "vitals": {"heart_rate": 84, "resp_rate": 16, "sbp": 122, "spo2": 99, "temp_c": 36.8},
    },
    {
        "case": "E15 stale vitals, 3 hours old",
        "expected_esi": 3,
        "patient_id": "EDGE15",
        "age_years": 68,
        "chief_complaint": "generalised weakness",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 95, "resp_rate": 18, "sbp": 110, "spo2": 94, "temp_c": 37.2},
    },
    {
        "case": "E16 obstetric bleeding at 30 weeks",
        "expected_esi": 2,
        "patient_id": "EDGE16",
        "age_years": 31,
        "chief_complaint": "vaginal bleeding at 30 weeks pregnant",
        "arrival_mode": "walk_in",
        "pregnant": True,
        "vitals": {"heart_rate": 104, "resp_rate": 18, "sbp": 108, "spo2": 99, "temp_c": 36.9, "pain_score": 5},
    },
    {
        "case": "E17 occult shock index (HR 118 / SBP 104)",
        "expected_esi": 2,
        "patient_id": "EDGE17",
        "age_years": 44,
        "chief_complaint": "dizziness on standing",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 118, "resp_rate": 20, "sbp": 104, "spo2": 97, "temp_c": 37.0, "gcs": 15},
    },
    {
        "case": "E18 family-history red flag only",
        "expected_esi": 4,
        "patient_id": "EDGE18",
        "age_years": 36,
        "chief_complaint": "father had a stroke, patient has a mild headache",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 74, "resp_rate": 15, "sbp": 120, "spo2": 99, "temp_c": 36.8, "pain_score": 3},
    },
    {
        "case": "E19 empty complaint, abnormal vitals only",
        "expected_esi": 2,
        "patient_id": "EDGE19",
        "age_years": 63,
        "chief_complaint": None,
        "arrival_mode": "ambulance",
        "vitals": {"heart_rate": 126, "resp_rate": 28, "sbp": 96, "spo2": 90, "temp_c": 38.6},
    },
    {
        "case": "E20 neonate, subtle presentation",
        "expected_esi": 2,
        "patient_id": "EDGE20",
        "age_years": 0.05,
        "chief_complaint": "not feeding well",
        "arrival_mode": "walk_in",
        "vitals": {"heart_rate": 178, "resp_rate": 62, "sbp": 64, "spo2": 94, "temp_c": 36.1},
    },
]


def _sample_vitals(true_esi: int, band: AgeBand, rng: np.random.Generator) -> Dict[str, float]:
    """Sample physiological vitals corresponding to true latent acuity."""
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
    """Simulate human nurse triage labeling with literature-documented bias patterns."""
    label = true_esi
    p_under = 0.10
    if ctx_bits["age_band"] >= AgeBand.OLDER_ADULT:
        p_under += 0.09     # blunted presentation in older adults
    if ctx_bits["severity_hint"] == "mild":
        p_under += 0.08     # stoic / under-reporting patients
    if ctx_bits["arrival_mode"] == "walk_in":
        p_under += 0.05     # lack of ambulance handover bias
    if ctx_bits["band_is_paediatric"]:
        p_under += 0.04     # adult norms misapplied to children
    r = rng.random()
    if r < p_under and label < 5:
        label += 1
    elif r < p_under + 0.12 and label > 1:
        label -= 1
    return int(np.clip(label, 1, 5))


def generate_cohort(
    n: int,
    seed: int = RANDOM_SEED,
    missingness: float = 0.18,
    surge: bool = False
) -> pd.DataFrame:
    """Generate a synthetic ED patient arrival cohort."""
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
        severity_hint = (
            "severe" if any(w in complaint for w in SEVERITY_LEXICON["severe"])
            else "mild" if "mild" in complaint else "unknown"
        )

        arrival = str(rng.choice(
            ["ambulance", "walk_in", "transfer"],
            p=[0.42, 0.55, 0.03] if true_esi <= 2 else [0.10, 0.88, 0.02]
        ))
        vit = _sample_vitals(true_esi, band, rng)

        miss_p = missingness * (1.6 if surge else 1.0) * (1.3 if arrival == "ambulance" else 1.0)
        for k in list(VitalSigns.CORE) + ["pain_score"]:
            if rng.random() < miss_p:
                vit[k] = None
        if rng.random() < 0.03:
            vit[str(rng.choice(list(VitalSigns.CORE)))] = float(rng.choice([0.0, 999.0, -5.0]))

        has_hist = rng.random() < 0.50
        prior = (
            [{"visit_id": f"v{j}", "esi": int(rng.integers(2, 6))} for j in range(int(rng.integers(1, 4)))]
            if has_hist else []
        )
        comorb = list(rng.choice(["diabetes", "copd", "chf", "ckd", "cancer"], size=int(rng.integers(0, 3)), replace=False)) if has_hist else []

        nurse = _nurse_label(true_esi, {
            "age_band": band,
            "severity_hint": severity_hint,
            "arrival_mode": arrival,
            "band_is_paediatric": band <= AgeBand.ADOLESCENT
        }, rng)

        p_adm = {1: 0.95, 2: 0.62, 3: 0.28, 4: 0.06, 5: 0.01}[true_esi]
        p_icu = {1: 0.72, 2: 0.18, 3: 0.03, 4: 0.004, 5: 0.0}[true_esi]
        p_crit = {1: 0.90, 2: 0.30, 3: 0.05, 4: 0.005, 5: 0.0}[true_esi]

        rows.append({
            "patient_id": f"SYN{i:05d}",
            "age_years": round(age, 2),
            "sex": str(rng.choice(["F", "M"])),
            "chief_complaint": complaint,
            "arrival_mode": arrival,
            "vitals": {**vit, "captured_at": None},
            "prior_visits": prior,
            "comorbidities": comorb,
            "immunocompromised": bool("cancer" in comorb and rng.random() < 0.6),
            "pregnant": bool(rng.random() < 0.03 and 15 <= age <= 45),
            "true_esi": true_esi,
            "nurse_esi": nurse,
            "admitted": int(rng.random() < p_adm),
            "icu_24h": int(rng.random() < p_icu),
            "critical_intervention": int(rng.random() < p_crit),
            "surge": int(surge),
        })
    return pd.DataFrame(rows)


def to_mimic_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Map cohort DataFrame into standard MIMIC-IV-ED column schema."""
    rows = []
    for i, r in enumerate(df.to_dict("records")):
        v = r.get("vitals") or {}
        temp_c = v.get("temp_c")
        temp_f = (temp_c * 9 / 5) + 32 if temp_c is not None else None
        rows.append({
            "stay_id": 10000000 + i,
            "subject_id": r["patient_id"],
            "gender": r.get("sex", "M"),
            "anchor_age": r["age_years"],
            "arrival_transport": "AMBULANCE" if r["arrival_mode"] == "ambulance" else "WALK IN",
            "chiefcomplaint": (r["chief_complaint"] or "").upper(),
            "temperature": round(temp_f, 1) if temp_f is not None else np.nan,
            "heartrate": v.get("heart_rate", np.nan),
            "resprate": v.get("resp_rate", np.nan),
            "o2sat": v.get("spo2", np.nan),
            "sbp": v.get("sbp", np.nan),
            "dbp": v.get("dbp", np.nan),
            "pain": str(int(v["pain_score"])) if v.get("pain_score") is not None else np.nan,
            "acuity": r["nurse_esi"],
            "disposition": "ADMITTED" if r.get("admitted", 0) else "HOME",
        })
    return pd.DataFrame(rows)
