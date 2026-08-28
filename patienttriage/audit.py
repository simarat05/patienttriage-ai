"""
Block 13: Cryptographic Tamper-Evident Audit Trail & Clinician Override Logger
==============================================================================
Maintains an append-only SHA-256 hash-chained ledger of every triage decision,
data quality degradation event, queue movement, and clinician override.
Complies with US-HIPAA 45 CFR 164.312(b) & EU-GDPR Art. 22 regulatory audit requirements.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from .age_bands import MODEL_VERSION
from .models import TriageResult


class AuditTrail:
    """Cryptographic hash-chained audit ledger for medical AI governance."""

    def __init__(self, actor_system: str = MODEL_VERSION):
        self.actor_system = actor_system
        self.entries: List[Dict[str, Any]] = []
        self.prev_hash: str = "GENESIS_BLOCK_00000000000000000000000000000000"

    @staticmethod
    def _canonical(obj: Any) -> str:
        """Produce deterministic JSON serialization for consistent hashing."""
        return json.dumps(obj, sort_keys=True, default=str)

    def append(
        self,
        event_type: str,
        payload: Dict[str, Any],
        actor_id: str = "SYSTEM",
        actor_role: str = "ALGORITHM"
    ) -> str:
        """Append an auditable event to the hash chain."""
        payload_copy = json.loads(self._canonical(payload))
        rec = {
            "seq": len(self.entries),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "actor_id": actor_id,
            "actor_role": actor_role,
            "actor_system": self.actor_system,
            "prev_hash": self.prev_hash,
            "payload": payload_copy,
        }
        entry_hash = hashlib.sha256(self._canonical(rec).encode("utf-8")).hexdigest()
        rec["hash"] = entry_hash
        self.entries.append(rec)
        self.prev_hash = entry_hash
        return entry_hash

    def verify(self) -> Tuple[bool, Optional[int]]:
        """Verify the integrity of the entire audit chain.
        Returns:
            (True, None) if completely intact.
            (False, corrupted_sequence_index) if tampering is detected.
        """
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

    def to_frame(self) -> pd.DataFrame:
        """Export audit log to tabular DataFrame."""
        return pd.DataFrame([
            {
                "Seq": e["seq"],
                "Timestamp": e["timestamp"][:19],
                "Event": e["event_type"],
                "Actor": f"{e['actor_id']} ({e['actor_role']})",
                "Hash": e["hash"][:12] + "...",
                "Prev Hash": e["prev_hash"][:12] + "...",
            }
            for e in self.entries
        ])


def record_override(
    audit: AuditTrail,
    result: TriageResult,
    new_esi: int,
    clinician_id: str,
    clinician_role: str,
    rationale: str,
    clinical_justification_category: str = "CLINICAL_GESTALT",
) -> Dict[str, Any]:
    """Capture clinician override of model triage recommendation."""
    if not (1 <= new_esi <= 5):
        raise ValueError(f"new_esi must be 1-5, got {new_esi}")
    if not rationale or len(rationale.strip()) < 8:
        raise ValueError("A documented clinical rationale of >= 8 characters is legally required for an override.")

    ev = {
        "encounter_id": result.encounter_id,
        "patient_id": result.patient_id,
        "model_esi": int(result.esi_level),
        "override_esi": new_esi,
        "direction": "ESCALATION" if new_esi < int(result.esi_level) else "DE_ESCALATION",
        "clinician_id": clinician_id,
        "clinician_role": clinician_role,
        "rationale": rationale.strip(),
        "category": clinical_justification_category,
        "model_confidence": round(result.confidence, 3),
        "model_conformal_set": result.conformal_set,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    audit_hash = audit.append(
        "CLINICIAN_OVERRIDE",
        ev,
        actor_id=clinician_id,
        actor_role=clinician_role
    )
    ev["audit_hash"] = audit_hash
    return ev
