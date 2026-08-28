"""
Block 12: Waiting Queue Manager, Dynamic Deterioration Loop & Surge Simulation
==============================================================================
Simulates real-world Emergency Department queue operations:
- Priority queue based on ESI level and arrival time
- Wait-time SLA breach detection and bounded escalation
- Serial in-waiting-room vitals re-assessment loop
- Simulated 3x surge conditions under fixed hospital resource constraints
"""

from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import pandas as pd

from .age_bands import (
    ESCALATION_FLOOR,
    REASSESS_INTERVAL_MINUTES,
    SAFE_WAIT_MINUTES,
    ESILevel,
)
from .cohort import generate_cohort
from .engine import TriageInferenceEngine
from .models import TriageResult

log = logging.getLogger("patienttriage.queue")


@dataclass(order=True)
class QueueEntry:
    """Entry in priority waiting queue. Sorted by (esi, arrived_at)."""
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
    """Manages ED waiting room patients, SLA breaches, and re-assessments."""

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
        """Score incoming patient and enqueue into waiting room."""
        now = now or datetime.now(timezone.utc)
        result = self.engine.score(payload)
        entry = QueueEntry(
            sort_key=self._key(int(result.esi_level), now),
            encounter_id=result.encounter_id,
            patient_id=result.patient_id,
            esi=int(result.esi_level),
            arrived_at=now,
            last_reassessed=now,
            escalations=[],
            result=result,
        )
        heapq.heappush(self.heap, entry)
        self.entries[result.encounter_id] = entry
        if self.audit_sink:
            self.audit_sink("TRIAGE_SCORED", result.to_row())
        return result

    def _reprioritise(self, entry: QueueEntry, new_esi: int, reason: str, now: datetime) -> None:
        """Escalate patient priority level in the queue."""
        old = entry.esi
        entry.esi = new_esi
        entry.sort_key = self._key(new_esi, entry.arrived_at)
        entry.escalations.append(reason)
        heapq.heapify(self.heap)
        ev = {
            "encounter_id": entry.encounter_id,
            "patient_id": entry.patient_id,
            "from_esi": old,
            "to_esi": new_esi,
            "reason": reason,
            "at": now.isoformat(),
        }
        self.events.append(ev)
        if self.audit_sink:
            self.audit_sink("QUEUE_ESCALATION", ev)

    def serve(self, now: datetime, capacity: int) -> int:
        """Transition up to `capacity` patients from waiting queue into clinical treatment."""
        served = 0
        waiting = sorted(
            [e for e in self.entries.values() if not e.in_treatment],
            key=lambda e: e.sort_key
        )
        for entry in waiting[:capacity]:
            entry.in_treatment = True
            served += 1
            if self.audit_sink:
                self.audit_sink("TREATMENT_STARTED", {
                    "patient_id": entry.patient_id,
                    "esi": entry.esi,
                    "waited_min": round((now - entry.arrived_at).total_seconds() / 60, 1)
                })
        return served

    def check_wait_breaches(self, now: datetime) -> List[Dict[str, Any]]:
        """Identify patients exceeding safe-wait time limits and escalate boundedly."""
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
                self._reprioritise(
                    entry,
                    entry.esi - 1,
                    f"wait-time SLA breach: {waited:.0f} min > {limit} min for ESI-{entry.esi}",
                    now
                )
            breaches.append({
                "patient_id": entry.patient_id,
                "waited_min": round(waited, 1),
                "esi": entry.esi,
                "repeat_breach": entry.breach_count > 1
            })
        return breaches

    def record_new_vitals(
        self,
        encounter_id: str,
        new_vitals: Dict[str, Any],
        now: Optional[datetime] = None
    ) -> Optional[Dict[str, Any]]:
        """Re-score waiting patient on newly recorded serial vitals. Ratchets acuity upward."""
        now = now or datetime.now(timezone.utc)
        entry = self.entries.get(encounter_id)
        if entry is None or entry.result is None:
            log.warning("record_new_vitals for unknown encounter %s", encounter_id)
            return None
        payload = {
            "patient_id": entry.patient_id,
            "age_years": entry.result.data_quality.completeness,
            "vitals": new_vitals
        }
        rescored = self.engine.score(payload)
        entry.last_reassessed = now
        if int(rescored.esi_level) < entry.esi:
            self._reprioritise(
                entry,
                int(rescored.esi_level),
                f"deterioration on re-check: {rescored.rationale[:90]}",
                now
            )
            return {"patient_id": entry.patient_id, "new_esi": entry.esi, "deteriorated": True}
        return {"patient_id": entry.patient_id, "new_esi": entry.esi, "deteriorated": False}

    def overdue_reassessments(self, now: datetime) -> List[Dict[str, Any]]:
        """Return list of patients whose serial vitals interval has elapsed."""
        out = []
        for e in self.entries.values():
            if e.in_treatment:
                continue
            since = (now - e.last_reassessed).total_seconds() / 60
            due = REASSESS_INTERVAL_MINUTES[ESILevel(e.esi)]
            if due and since > due:
                out.append({
                    "patient_id": e.patient_id,
                    "esi": e.esi,
                    "minutes_since_reassessment": round(since, 1)
                })
        return out

    def board(self) -> pd.DataFrame:
        """Render clinical tracking board view."""
        rows = [
            {
                "patient_id": e.patient_id,
                "esi": e.esi,
                "arrived": e.arrived_at.strftime("%H:%M"),
                "escalations": len(e.escalations),
                "in_treatment": e.in_treatment,
                "confidence": f"{e.result.confidence:.0%}" if e.result else "N/A",
                "flagged": bool(
                    e.result
                    and (e.result.escalated or e.result.data_quality.degraded or e.result.contradiction_flag)
                ),
            }
            for e in self.entries.values()
        ]
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values(["esi", "arrived"]).reset_index(drop=True)


def run_shift(
    engine: TriageInferenceEngine,
    n_patients: int,
    hours: float,
    surge: bool,
    seed: int,
    audit_sink: Optional[Callable] = None,
    beds: int = 8,
    mean_treatment_min: float = 55.0
) -> Dict[str, Any]:
    """Execute a simulated ED clinical shift under normal or surge volume."""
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
        "surge": surge,
        "n_patients": n_patients,
        "shift_hours": hours,
        "still_waiting": len(waits),
        "mean_wait_min": float(np.mean(waits)) if waits else 0.0,
        "max_wait_min": float(np.max(waits)) if waits else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "queue_escalations": escalated_count,
        "total_events": len(qm.events),
    }
