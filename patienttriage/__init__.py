"""
PatientTriage.ai
================
AI-Assisted Emergency Department Triage Decision Support Engine
Accenture Innovation Challenge 2026 | Problem Track 2

Modules:
- age_bands: PALS/APLS-aligned physiological age-bands & vital ranges (Block 1)
- models: Core data models, DataQualityReport, & defensive parser (Block 2)
- vitals: Vital signs acuity scoring & dominant-channel aggregator (Block 3)
- nlp: Clinical NLP extraction, assertion, & negation engine (Block 4)
- rules: Deterministic safety floor rule layer & contradiction check (Block 5)
- cohort: Synthetic cohort generator & MIMIC schema mapping (Block 6)
- ml_models: Feature engineering, asymmetric cost matrix, & ML training (Block 7)
- calibration: Vector isotonic calibration & conformal prediction (Block 8)
- engine: End-to-end TriageInferenceEngine & decision router (Block 9)
- evaluation: Multi-model evaluation matrix & ablation benchmarks (Block 10)
- fairness: Subgroup safety & demographic disparity audit (Block 11)
- queue_manager: Priority queue, deterioration monitoring & 3x surge simulation (Block 12)
- audit: SHA-256 tamper-evident audit ledger & clinician override logger (Block 13)
- data_loaders: Public datasets & MIMIC-IV-ED migration connector (Block 14)
- limitations: Clinical governance, assumptions, & risk matrix (Block 15)
- app: Interactive Gradio clinician dashboard UI (Block 16)
"""

from .age_bands import (
    AgeBand,
    ESILevel,
    MODEL_VERSION,
    RANDOM_SEED,
    resolve_age_band,
    vital_reference_table,
)
from .audit import AuditTrail, record_override
from .calibration import OrdinalConformal, VectorCalibrator, expected_calibration_error
from .cohort import EDGE_CASES, generate_cohort, to_mimic_schema
from .engine import TriageInferenceEngine
from .evaluation import triage_metrics
from .fairness import subgroup_audit
from .ml_models import COST_MATRIX, build_cost_matrix, fit_model
from .models import (
    DataQualityReport,
    MalformedPayloadError,
    PatientContext,
    TriageEngineError,
    TriageResult,
    VitalSigns,
    parse_payload,
)
from .nlp import ClinicalNLPExtractor
from .queue_manager import QueueManager, run_shift
from .rules import detect_contradiction, rule_layer
from .vitals import score_vitals, shock_index

__version__ = "0.3.0"
__all__ = [
    "AgeBand",
    "AuditTrail",
    "ClinicalNLPExtractor",
    "DataQualityReport",
    "EDGE_CASES",
    "ESILevel",
    "MalformedPayloadError",
    "OrdinalConformal",
    "PatientContext",
    "QueueManager",
    "RANDOM_SEED",
    "TriageEngineError",
    "TriageInferenceEngine",
    "TriageResult",
    "VectorCalibrator",
    "VitalSigns",
    "build_cost_matrix",
    "detect_contradiction",
    "expected_calibration_error",
    "fit_model",
    "generate_cohort",
    "parse_payload",
    "record_override",
    "resolve_age_band",
    "rule_layer",
    "run_shift",
    "score_vitals",
    "shock_index",
    "subgroup_audit",
    "to_mimic_schema",
    "triage_metrics",
    "vital_reference_table",
]
