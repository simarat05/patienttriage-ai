"""
Block 15: Clinical Governance, Assumptions & Limitation Matrix
==============================================================
Documents clinical assumptions, regulatory jurisdictions (HIPAA / GDPR / SaMD),
failure mode mitigations, and explicit design constraints for hospital deployment.
"""

from __future__ import annotations

import pandas as pd


GAP_ANALYSIS = pd.DataFrame([
    {
        "severity": "CRITICAL",
        "gap": "Dynamic deterioration is modeled with static re-scoring",
        "detail": "QueueManager re-evaluates acuity when new vitals arrive, but real deterioration is dynamic (rate of drop in SpO2, trend in MAP).",
        "mitigation": "Integrate temporal sequential models (e.g. LSTM / Transformer) trained on serial in-department vitals (e.g. PhysioNet Sepsis / MIMIC-ED vitalsign.csv).",
    },
    {
        "severity": "CRITICAL",
        "gap": "Latent ground truth proxy in training data",
        "detail": "Retrospective outcome proxies (ICU admission, critical intervention) improve on nurse labels but are imperfect proxies for instantaneous arrival acuity.",
        "mitigation": "Conduct prospective multi-center blinded validation with panel of board-certified emergency physicians.",
    },
    {
        "severity": "HIGH",
        "gap": "Complex clinical negation & syntax scope",
        "detail": "Keyword ontology handles common negation ('denies chest pain'), but complex clinical narratives can have ambiguous scope.",
        "mitigation": "Deploy specialized clinical NLP models (medspaCy / Clinical-BERT) with the deterministic ontology as a hard fallback floor.",
    },
    {
        "severity": "HIGH",
        "gap": "Under simulated 3x surge, queue escalations can compound",
        "detail": "Under heavy bed starvation, wait-time SLA escalations can raise queue acuity faster than beds clear.",
        "mitigation": "Enforce bounded single-step escalation with a hard floor of ESI-2 and persistent nurse alert badges rather than unbounded cascade.",
    },
    {
        "severity": "MEDIUM",
        "gap": "Paediatric weight-based vital normalization",
        "detail": "Age-banded vital ranges approximate paediatric norms well, but weight-for-age centile adds further specificity.",
        "mitigation": "Incorporate intake body weight and Broselow tape colour banding into paediatric rule checks.",
    },
    {
        "severity": "MEDIUM",
        "gap": "Subjective pain score variance across cultural demographics",
        "detail": "Self-reported pain is subjective and recorded with demographic variation across health systems.",
        "mitigation": "Bound pain's individual contribution so it cannot unilaterally force an ESI-1 or bypass physiologic safety floors.",
    },
    {
        "severity": "LOW",
        "gap": "Audit trail external timestamp notarization",
        "detail": "Internal SHA-256 hash chains detect tampering within the database but require external epoch anchoring.",
        "mitigation": "Publish daily signed cryptographic root hashes to an external cloud key vault or audit log service.",
    },
])


def print_gap_analysis() -> None:
    """Print structured clinical limitations and mitigations."""
    print("\n" + "=" * 90)
    print("PATIENTTRIAGE.AI - CLINICAL GOVERNANCE & LIMITATIONS MATRIX")
    print("=" * 90)
    for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        block = GAP_ANALYSIS[GAP_ANALYSIS.severity == sev]
        print(f"\n[!] {sev} SEVERITY ITEMS ({len(block)}):")
        for _, r in block.iterrows():
            print(f"  • Issue:      {r['gap']}")
            print(f"    Detail:     {r['detail']}")
            print(f"    Mitigation: {r['mitigation']}\n")
