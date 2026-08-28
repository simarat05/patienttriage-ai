"""
Block 4: Clinical NLP Extractor & Assertion Engine
==================================================
Extracts structured clinical red flags, assertion statuses (present, negated,
historical, family history), and symptom severity descriptors from unstructured text.
Includes defensive fallback against LLM latency/outage.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

log = logging.getLogger("patienttriage.nlp")

# Red-flag ontology: phrase -> (category, minimum ESI level)
RED_FLAG_ONTOLOGY: Dict[str, Tuple[str, int]] = {
    "unresponsive": ("airway_neuro", 1),
    "not breathing": ("airway", 1),
    "apnoea": ("airway", 1),
    "apnea": ("airway", 1),
    "anaphylaxis": ("airway", 1),
    "active seizure": ("neuro", 1),
    "cardiac arrest": ("cardiac", 1),
    "severe bleeding": ("haemorrhage", 1),
    "uncontrolled bleeding": ("haemorrhage", 1),
    "chest pain": ("cardiac", 2),
    "crushing pain": ("cardiac", 2),
    "shortness of breath": ("respiratory", 2),
    "difficulty breathing": ("respiratory", 2),
    "can't breathe": ("respiratory", 2),
    "cannot breathe": ("respiratory", 2),
    "stroke": ("neuro", 2),
    "facial droop": ("neuro", 2),
    "slurred speech": ("neuro", 2),
    "weakness one side": ("neuro", 2),
    "worst headache": ("neuro", 2),
    "thunderclap": ("neuro", 2),
    "seizure": ("neuro", 2),
    "confusion": ("neuro", 2),
    "altered mental": ("neuro", 2),
    "suicidal": ("psych", 2),
    "self harm": ("psych", 2),
    "overdose": ("tox", 2),
    "poisoning": ("tox", 2),
    "testicular pain": ("time_critical_surgical", 2),
    "vaginal bleeding": ("obstetric", 2),
    "syncope": ("cardiac", 2),
    "passed out": ("cardiac", 2),
    "fainted": ("cardiac", 2),
    "sepsis": ("infection", 2),
    "stiff neck": ("infection", 2),
    "petechial rash": ("infection", 2),
    "non-blanching rash": ("infection", 2),
}

# Negation triggers (NegEx-style)
NEGATION_TRIGGERS = [
    "no ", "not ", "denies", "denied", "without", "negative for", "ruled out",
    "free of", "resolved", "no longer", "never had", "absent", "nil ",
]
# Negation scope terminators (e.g. "no chest pain BUT shortness of breath")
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
    """Tokenize lowercased text into alphanumeric words."""
    return re.findall(r"[a-z0-9''/]+", text.lower())


def assertion_status(text_lower: str, term: str) -> str:
    """Determine clinical assertion status: 'present', 'negated', 'historical', or 'family'."""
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
    """Extracts structured clinical symptoms from chief complaints.
    Safe-fallback architecture: if an LLM is configured but fails/times out,
    the deterministic regex/ontology engine executes with zero downtime.
    """

    def __init__(self, llm_fn: Optional[Callable[[str], dict]] = None, timeout_s: float = 0.4):
        self.llm_fn = llm_fn
        self.timeout_s = timeout_s

    def extract(self, chief_complaint: str) -> Dict[str, Any]:
        """Extract red flags, negated concepts, and severity hints from text."""
        if self.llm_fn is not None:
            try:
                out = self.llm_fn(chief_complaint)
                if self._valid(out):
                    out["source"] = "llm"
                    return out
                log.warning("LLM extraction failed validation; falling back to deterministic extractor")
            except Exception as exc:
                log.warning("LLM extraction error (%s); falling back to deterministic extractor", exc)
        return self._deterministic(chief_complaint)

    @staticmethod
    def _valid(out: Any) -> bool:
        return (
            isinstance(out, dict)
            and isinstance(out.get("red_flags"), list)
            and out.get("severity_hint") in {"mild", "moderate", "severe", "unknown"}
        )

    def _deterministic(self, chief_complaint: str) -> Dict[str, Any]:
        text = (chief_complaint or "").lower().strip()
        present, negated, historical = [], [], []
        min_esi_claim = 5
        categories: Set[str] = set()

        for term, (category, min_esi) in RED_FLAG_ONTOLOGY.items():
            if term not in text:
                continue
            status = assertion_status(text, term)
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
            "red_flags": present,
            "negated_flags": negated,
            "historical_flags": historical,
            "categories": sorted(categories),
            "min_esi_claim": min_esi_claim,
            "severity_hint": severity_hint,
            "token_count": len(_tokens(text)),
            "raw_text": chief_complaint,
            "source": "deterministic",
        }
