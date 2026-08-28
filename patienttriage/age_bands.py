"""
Block 1: Physiological Age-Bands & Reference Bounds
===================================================
Defines PALS/APLS-aligned physiological age bands, vital sign reference ranges,
weight matrices, and safe-wait thresholds.

Aligned with Emergency Severity Index (ESI) 5-level framework.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import Dict, List, Tuple
import pandas as pd


MODEL_VERSION = "prototype-v0.3"
JURISDICTION = "US-HIPAA"          # Drives audit-trail + retention behaviour
RETENTION_DAYS = 6 * 365           # HIPAA 45 CFR 164.316(b)(2): 6 years
RANDOM_SEED: int = 20260821        # Reproducible random state



class ESILevel(IntEnum):
    """Emergency Severity Index. 1 = most acute, 5 = least acute."""
    ESI_1 = 1   # Immediate life-saving intervention required (Resuscitation)
    ESI_2 = 2   # High risk / severe pain / severe distress - cannot wait (Emergent)
    ESI_3 = 3   # Stable, >=2 resources predicted (Urgent)
    ESI_4 = 4   # Stable, 1 resource predicted (Less Urgent)
    ESI_5 = 5   # Stable, 0 resources predicted (Non-Urgent)


class AgeBand(IntEnum):
    """PALS/APLS-aligned physiological bands.
    Deliberately finer than a standard 3-band split because an 18-month-old
    and an 11-year-old share almost no vital-sign norms.
    """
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
    (28 / 365.0, AgeBand.NEONATE),
    (1.0, AgeBand.INFANT),
    (3.0, AgeBand.TODDLER),
    (6.0, AgeBand.PRESCHOOL),
    (12.0, AgeBand.SCHOOL_AGE),
    (18.0, AgeBand.ADOLESCENT),
    (65.0, AgeBand.ADULT),
    (80.0, AgeBand.OLDER_ADULT),
    (float("inf"), AgeBand.GERIATRIC),
]


def resolve_age_band(age_years: float) -> AgeBand:
    """Map continuous age in years to physiological band. Total function."""
    if age_years is None or not math.isfinite(age_years) or age_years < 0:
        raise ValueError(f"age_years must be a finite non-negative number, got {age_years!r}")
    for edge, band in AGE_BAND_EDGES:
        if age_years < edge:
            return band
    return AgeBand.GERIATRIC


# (normal_low, normal_high, critical_low, critical_high)
VitalBand = Tuple[float, float, float, float]

VITAL_RANGES: Dict[AgeBand, Dict[str, VitalBand]] = {
    AgeBand.NEONATE: {
        "heart_rate": (100, 180, 80, 220),
        "resp_rate": (30, 60, 20, 80),
        "sbp": (60, 90, 45, 110),
        "spo2": (95, 100, 88, 100),
        "temp_c": (36.5, 37.5, 36.0, 38.0),
    },
    AgeBand.INFANT: {
        "heart_rate": (100, 160, 80, 210),
        "resp_rate": (30, 53, 18, 75),
        "sbp": (65, 100, 50, 120),
        "spo2": (95, 100, 88, 100),
        "temp_c": (36.5, 37.5, 36.0, 39.0),
    },
    AgeBand.TODDLER: {
        "heart_rate": (90, 150, 70, 200),
        "resp_rate": (22, 37, 15, 60),
        "sbp": (70, 105, 55, 125),
        "spo2": (95, 100, 88, 100),
        "temp_c": (36.5, 37.5, 35.5, 39.5),
    },
    AgeBand.PRESCHOOL: {
        "heart_rate": (80, 140, 65, 190),
        "resp_rate": (20, 28, 14, 50),
        "sbp": (75, 110, 60, 130),
        "spo2": (95, 100, 88, 100),
        "temp_c": (36.5, 37.5, 35.5, 40.0),
    },
    AgeBand.SCHOOL_AGE: {
        "heart_rate": (70, 120, 55, 180),
        "resp_rate": (18, 25, 12, 45),
        "sbp": (80, 115, 65, 140),
        "spo2": (95, 100, 88, 100),
        "temp_c": (36.5, 37.5, 35.5, 40.0),
    },
    AgeBand.ADOLESCENT: {
        "heart_rate": (60, 100, 45, 160),
        "resp_rate": (12, 20, 9, 35),
        "sbp": (90, 120, 70, 160),
        "spo2": (95, 100, 88, 100),
        "temp_c": (36.5, 37.5, 35.0, 40.0),
    },
    AgeBand.ADULT: {
        "heart_rate": (60, 100, 40, 150),
        "resp_rate": (12, 20, 8, 32),
        "sbp": (90, 140, 70, 200),
        "spo2": (94, 100, 88, 100),
        "temp_c": (36.0, 37.8, 35.0, 40.0),
    },
    AgeBand.OLDER_ADULT: {
        "heart_rate": (55, 100, 40, 145),
        "resp_rate": (12, 22, 8, 30),
        "sbp": (100, 145, 80, 200),
        "spo2": (92, 100, 86, 100),
        "temp_c": (36.0, 37.8, 35.0, 39.5),
    },
    AgeBand.GERIATRIC: {
        "heart_rate": (55, 100, 40, 140),
        "resp_rate": (12, 22, 8, 30),
        "sbp": (100, 145, 85, 200),
        "spo2": (92, 100, 86, 100),
        "temp_c": (36.0, 37.5, 35.0, 39.0),
    },
}

# Per-vital weights for aggregate score
VITAL_WEIGHTS: Dict[AgeBand, Dict[str, float]] = {
    band: {"heart_rate": 1.0, "resp_rate": 1.3, "sbp": 1.2, "spo2": 1.5, "temp_c": 0.7}
    for band in AgeBand
}
for _b in (AgeBand.OLDER_ADULT, AgeBand.GERIATRIC):
    VITAL_WEIGHTS[_b]["heart_rate"] = 0.6   # beta-blockade / pacing blunts HR
    VITAL_WEIGHTS[_b]["temp_c"] = 0.5       # blunted febrile response
    VITAL_WEIGHTS[_b]["resp_rate"] = 1.6    # tachypnoea is earliest reliable sign
for _b in (AgeBand.NEONATE, AgeBand.INFANT, AgeBand.TODDLER):
    VITAL_WEIGHTS[_b]["temp_c"] = 1.2       # hypothermia in neonates/infants is ominous
    VITAL_WEIGHTS[_b]["resp_rate"] = 1.5

SENSOR_PLAUSIBLE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "heart_rate": (10, 300),
    "resp_rate": (0, 80),
    "sbp": (20, 300),
    "spo2": (10, 100),
    "temp_c": (20.0, 44.0),
    "pain_score": (0, 10),
}

# Maximum safe wait time to physician (minutes), ESI aligned
SAFE_WAIT_MINUTES: Dict[ESILevel, int] = {
    ESILevel.ESI_1: 0,
    ESILevel.ESI_2: 10,
    ESILevel.ESI_3: 30,
    ESILevel.ESI_4: 60,
    ESILevel.ESI_5: 120,
}

# Re-assessment interval for waiting patients
REASSESS_INTERVAL_MINUTES: Dict[ESILevel, int] = {
    ESILevel.ESI_1: 0,
    ESILevel.ESI_2: 10,
    ESILevel.ESI_3: 30,
    ESILevel.ESI_4: 60,
    ESILevel.ESI_5: 60,
}

# Asymmetric cost weights
UNDER_TRIAGE_WEIGHT = 2.0
OVER_TRIAGE_WEIGHT = 1.0

# Decision-router thresholds
CONFIDENCE_ESCALATION_THRESHOLD = 0.50
CONFORMAL_ALPHA = 0.07          # Target ~93% coverage
ACUTE_MASS_THRESHOLD = 0.35
ESCALATION_FLOOR = ESILevel.ESI_2  # Uncertainty escalates to 2, never 1
DAMPING = 0.33                     # Dominant channel dampening
MIN_VITALS_FOR_LOW_ACUITY = 3      # Missing-data safety floor

AGE_SPANS = [
    "< 28 days", "28 d - 12 mo", "1 - 2 yr", "3 - 5 yr", "6 - 11 yr",
    "12 - 17 yr", "18 - 64 yr", "65 - 79 yr", "80+ yr"
]

VITAL_LABELS = {
    "heart_rate": "Heart rate (bpm)",
    "resp_rate": "Breaths/min",
    "sbp": "Systolic BP",
    "spo2": "Oxygen sat (%)",
    "temp_c": "Temp (°C)"
}


def vital_reference_table() -> pd.DataFrame:
    """Generate clinical reference table of normal vital sign ranges per age band."""
    rows = []
    for band, span in zip(AgeBand, AGE_SPANS):
        row = {"Age band": band.name.replace("_", " ").title(), "Age": span}
        for vital, (n_lo, n_hi, _, _) in VITAL_RANGES[band].items():
            fmt = "{:.1f}" if vital == "temp_c" else "{:.0f}"
            row[VITAL_LABELS[vital]] = f"{fmt.format(n_lo)} - {fmt.format(n_hi)}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Age band")
