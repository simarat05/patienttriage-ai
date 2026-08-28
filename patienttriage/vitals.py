"""
Block 3: Vital-Sign Acuity Engine & Dominant-Channel Aggregation
===============================================================
Computes single-vital severities, Shock Index, and aggregate multi-vital acuity.
Uses a dominant-channel floor with damped noisy-OR remainder to prevent the
critical 'dilution bug' where a life-threatening single vital is hidden by 4 normal ones.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from .age_bands import (
    AgeBand,
    DAMPING,
    VITAL_RANGES,
    VITAL_WEIGHTS,
)
from .models import VitalSigns


def vital_severity(name: str, value: float, band: AgeBand) -> float:
    """Map one vital to a 0.0 - 1.0 severity using age-banded reference bounds.

    Returns:
        0.0 inside normal range; ramps linearly to 1.0 at critical boundary;
        saturates at 1.0 beyond critical boundary.
    """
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
    """Glasgow Coma Scale severity. GCS <= 8 saturates at 1.0 (airway compromise)."""
    if gcs is None:
        return 0.0
    if gcs <= 8:
        return 1.0
    return float(max(0.0, (15 - gcs) / 7.0))


def shock_index(vitals: VitalSigns) -> Optional[float]:
    """Shock Index = Heart Rate / Systolic BP.
    In adults, SI > 0.9 flags occult haemorrhage, sepsis, or cardiogenic shock.
    """
    if vitals.heart_rate and vitals.sbp and vitals.sbp > 0:
        return vitals.heart_rate / vitals.sbp
    return None


def score_vitals(vitals: VitalSigns, band: AgeBand) -> Tuple[float, Dict[str, float]]:
    """Aggregate per-vital severities into a single 0-1 physiological acuity.

    Mathematical Formulation:
        top       = max_i (w_i * s_i)
        remainder = 1 - PROD_{j != top} (1 - DAMPING * w_j * s_j)
        aggregate = 1 - (1 - top) * (1 - remainder)

    Ensures that a single critical reading (e.g. SpO2 82%) sets the floor at 1.00
    and cannot be diluted away by 4 normal vitals.
    """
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
    weighted = {
        n: min(1.0, weights.get(n, 1.0 if n == "gcs" else 0.5) * s)
        for n, s in sev.items()
    }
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
