# 🏥 PatientTriage.ai
### AI-Assisted Emergency Department Triage Decision Support Engine
**Accenture Innovation Challenge 2026 | Round 2 — Problem Track 2: PatientTriage.ai**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B.svg)](https://patienttriage-ai-myjrm2tgvxrvhjsbraxatz.streamlit.app/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Clinical Framework: ESI v4](https://img.shields.io/badge/Clinical%20Framework-ESI%205--Level-red.svg)](https://www.ahrq.gov/patient-safety/settings/emergency-dept/esi.html)
[![Jurisdiction: HIPAA & GDPR](https://img.shields.io/badge/Governance-HIPAA%20%7C%20GDPR%20Ready-emerald.svg)]()

## 🔗 **[Try the live demo →](https://patienttriage-ai-myjrm2tgvxrvhjsbraxatz.streamlit.app/)**

Pick a preset patient, or enter your own. The **Live ED board** tab runs a full
shift with a 3× surge toggle.

> ⚠️ **Prototype — not clinically validated.** Trained and evaluated on a
> synthetic cohort calibrated to published MIMIC-IV-ED marginals. Every figure
> below is a pipeline sanity check, not a clinical result. Not safe for patient
> care without clinical, regulatory and information-governance review.

---

## 📌 Executive Summary

In emergency departments processing 100 to 500+ arrivals daily, triage decisions
must be made within seconds by time-pressured clinicians working from imperfect,
sparse or noisy information. Standard machine learning solutions carry **silent
safety risks**:

1. **The dilution bug.** Averaging deviations across five vital signs buries an
   isolated life-threatening finding (SpO₂ of 82%) beneath four normal vitals.
2. **Paediatric and geriatric blindness.** A single adult vital range causes
   severe under-triage in infants — 38.5 °C is an ESI-2 emergency in a
   3-month-old and routine in an adult.
3. **Cloning human nurse bias.** Training directly on retrospective nurse labels
   perpetuates existing under-triage against stoic, walk-in and older patients.
4. **Uncalibrated confidence.** Presenting a heuristic confidence score
   manufactures false reassurance with no coverage guarantee behind it.

**PatientTriage.ai** addresses these through a **hybrid safety-floor
architecture**: a deterministic physiological rule layer paired with a
cost-calibrated gradient-boosted model, backed by **conformal prediction sets**
and a **SHA-256 hash-chained audit ledger**.

---

## 📊 Evaluation Results

Held-out test cohort, **N = 2,700**, synthetic and calibrated to MIMIC-IV-ED
marginals.

| Metric | Human nurse (simulated) | Naive ML | **PatientTriage.ai** |
|:---|:---:|:---:|:---:|
| **Critical under-triage** | 18.4% | 3.6% | **0.0%** |
| **ESI 1/2 sensitivity** | 81.6% | 96.4% | **100.0%** |
| Exact level agreement | 70.1% | **89.9%** | 61.6% |
| Over-triage rate | 11.8% | 4.8% | 38.4% |
| Quadratic Cohen's κ | 0.767 | **0.901** | 0.556 |
| AUROC, critical outcome | 0.778 | 0.815 | 0.740 |
| Expected calibration error | — | — | **2.1%** |
| Conformal coverage (α = 0.07) | — | — | **90.6%** |
| P95 inference latency | — | — | **1.6 ms** |

### ⚡ The result worth looking at twice

**The naive model has the highest accuracy in the table — and roughly ten times
the critical under-triage.**

Trained on nurse-assigned labels with a symmetric loss, it learns to reproduce
nurse behaviour including a documented under-triage bias, then scores well on
held-out nurse labels *because it reproduces the same errors the test set
contains*. It looks best and is quietly the most dangerous option.

PatientTriage.ai trades **26.6 points of over-triage** for **eliminating
critical under-triage entirely**. That trade is deliberate, measured, and
tunable — the operating-point sweep in Block 10 shows the full curve.

Accuracy is the wrong headline for triage. This repository is largely an
argument for that claim.

---

## 🧪 20 Edge-Case Benchmark

Hand-authored high-risk presentations, evaluated separately from the population
because a random sample of 2,700 contains almost none of them.

**Result: 0 / 20 under-triaged, 15 / 20 exact, 6 / 20 flagged for review.**

```
✓ E01 Geriatric occult shock (mild self-report)     -> ESI-2  (physiological instability)
✓ E02 Isolated severe hypoxia, SpO2 82%             -> ESI-1  (hard criterion)
✓ E03 Febrile 3-month-old infant, 38.5°C            -> ESI-2  (PALS febrile infant rule)
✓ E04 75-year-old, identical 38.5°C fever           -> ESI-2  (age-adjusted)
✓ E05 Zero-history patient, no vitals recorded      -> ESI-3  (missing-data floor)
✓ E06 Negated red flag ("denies chest pain")        -> ESI-3  (no false positive escalation)
✓ E07 Historical flag ("hx of seizure", refill)     -> ESI-4
✓ E08 Corrupted sensor, SpO2 = 300%                 -> ESI-2  (channel dropped, patient kept)
✓ E09 Thunderclap headache, normal vitals           -> ESI-2  (red-flag neuro)
✓ E10 Immunocompromised oncology fever              -> ESI-2  (neutropenic risk)
... plus 10 further paediatric, trauma, toxicologic, obstetric and psychiatric cases.
```

The five non-exact results are all **over-triage by one level** on genuinely
low-acuity patients — the cheap error, and the intended direction.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    A[Patient Intake Payload<br/>Vitals + Complaint + Context] --> B[Block 2: Fail-Degraded Ingestion<br/>Plausibility & Staleness]
    B --> C[Block 1: PALS/APLS Age-Banding<br/>Neonate to Geriatric]

    C --> D[Block 3: Vital Acuity Engine<br/>Dominant Channel + Damped Remainder]
    C --> E[Block 4: Clinical NLP Extractor<br/>Negation Scope & Red-Flag Ontology]

    D --> F{Contradiction Check<br/>Narrative vs Physiology}
    E --> F

    F --> G[Block 5: Deterministic Safety Floor<br/>ESI 1/2 Rules + Resource Prediction]
    F --> H[Block 7: Gradient-Boosted ML Layer<br/>Outcome-Corrected Labels]

    H --> I[Block 8: Isotonic Calibration]
    I --> J[Block 8: Conformal Prediction<br/>Ordinal APS, 90.6% empirical coverage]

    G --> K[Block 9: Decision Router<br/>Min-Acuity Rule + Bayes Cost Matrix]
    J --> K

    K --> L[Block 9: Triage Result<br/>ESI + Confidence + Conformal Set]
    L --> M[Block 12: Queue Manager<br/>Priority Heap + Deterioration Loop]
    L --> N[Block 13: SHA-256 Audit Ledger<br/>Tamper-Evident Override Log]
```

### Three design commitments

**The rule layer is a floor, not a suggestion.** The model can make a patient
*more* acute, never less. A governance committee can read every rule and change
a threshold without retraining anything.

**Asymmetry lives in a table, not a loss function.** Under-triage costs more
than over-triage — but that sits in a 5×5 cost matrix anyone can argue with,
rather than baked into an objective nobody can inspect.

**Uncertainty escalates by one level, floored at ESI-2.** Routing every
uncertain case to ESI-1 floods the resuscitation bay, and staff stop believing
the flag — which costs you the true ESI-1s too.

---

## 🧱 The 16 Architectural Blocks

| Block | Component | Purpose & Clinical Innovation |
|:---|:---|:---|
| **1** | `age_bands.py` | **9 PALS/APLS-aligned age bands** (neonate to geriatric). Distinct normal *and* critical vital thresholds per band. |
| **2** | `models.py` | **Fail-degraded ingestion.** Identifiable patients are never dropped over a sensor fault (SpO₂ = 300%). Corrupted channels dropped with a review flag. |
| **3** | `vitals.py` | **Dominant-channel aggregator.** `top = max(wᵢ·sᵢ)` plus damped remainder. Eliminates the mean dilution bug. Shock index (HR/SBP). |
| **4** | `nlp.py` | **Clinical assertion engine.** NegEx-style negation windowing and terminator scope ("no chest pain *but* shortness of breath"). |
| **5** | `rules.py` | **Deterministic safety floor.** ESI handbook hierarchy A/B → C → missing-data floor → D. Asymmetric contradiction detection. |
| **6** | `cohort.py` | **Calibrated synthetic cohort (N = 9,000)** matching MIMIC-IV-ED marginals. Simulates nurse labelling bias and objective ICU outcomes. |
| **7** | `ml_models.py` | **Outcome-corrected labels.** Trains on ICU-transfer and admission signals to break the label-cloning loop. Asymmetric Bayes cost matrix. |
| **8** | `calibration.py` | **Isotonic calibration + split conformal.** ECE 6.5% → **2.1%**; empirical coverage **90.6%** at α = 0.07. |
| **9** | `engine.py` | **Inference engine and decision router.** Combines safety floor with Bayes decision, synthesises rationale, bounds escalation at ESI-2. |
| **10** | `evaluation.py` | **Five-configuration evaluation matrix** plus the under-triage-weight operating-point sweep. |
| **11** | `fairness.py` | **Subgroup safety audit** across paediatric, geriatric, walk-in and sparsely-observed patients. |
| **12** | `queue_manager.py` | **Priority queue and 3× surge simulation.** Wait-time SLAs, waiting-room re-assessment, bed-starved shifts. |
| **13** | `audit.py` | **SHA-256 hash-chained ledger.** Each entry commits to its predecessor, so any historical edit breaks verification. |
| **14** | `data_loaders.py` | **MIMIC-IV-ED connector** handling the °F → °C conversion and free-text pain parsing. |
| **15** | `limitations.py` | **Gap analysis.** Eleven documented limitations with specific fixes. |
| **16** | `app.py` | **Clinician dashboard.** Real-time ESI card, confidence, driver attribution, override logging. |

---

## 🚀 Quickstart

```bash
git clone https://github.com/simarat05/patienttriage-ai.git
cd patienttriage-ai

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Full pipeline** — training, calibration, benchmarks, fairness audit, surge
simulation, override verification:

```bash
python main.py
```

**Interactive dashboard:**

```bash
streamlit run streamlit_app.py
```

---

## ⚠️ What This Still Gets Wrong

Block 15 documents eleven gaps. The two that matter most:

**Deterioration is a static re-score, not a model.** The system detects a patient
who is *already* abnormal but cannot see a trajectory. A heart rate climbing
88 → 96 → 108 with every reading inside the normal band is the most predictive
pattern in a waiting room, and this system is blind to it.

**Nothing is validated against a real outcome.** Every figure above is measured
against a latent truth this repository generates itself. The generator encodes
assumptions about how acuity maps to vitals; the model learns them back. That is
circular, and no amount of internal consistency fixes it.

**Under sustained surge the escalation loop saturates.** Measured in Block 12:
at 3× load most of the board reaches ESI-2. Each escalation is individually
correct and the aggregate is useless — when most of the board is red, priority
stops carrying information. That needs a capacity-aware policy, not a louder
alarm.

### Deployment roadmap

| Phase | What | Gate to next phase |
|:---|:---|:---|
| **1. Silent** | Scores logged, never shown. Retrospective run on MIMIC-IV-ED. | Critical under-triage below target on real outcomes |
| **2. Shadow** | Shown to staff, advisory only. Overrides captured. | Override rate stable; no subgroup disparity |
| **3. Assistive** | Integrated into triage workflow | Prospective evaluation |

Nothing skips phase 1.

---

## 🔒 Governance & Compliance

- **HIPAA 45 CFR §164.312(b) / §164.316(b)(2).** All assessments, model versions
  and clinician overrides are written to a SHA-256 hash-chained ledger with
  6-year retention. The chain is tamper-*evident*, not tamper-proof — production
  requires genuine WORM storage and an external anchor for the head hash.
- **GDPR Article 22.** No autonomous or irreversible triage action. The engine is
  strictly advisory clinical decision support; clinicians retain full override
  authority, including de-escalation. Note that Art. 17 erasure conflicts with an
  append-only ledger — resolved by storing pseudonymous IDs with the mapping held
  in an erasable keystore.
- **Fail-degraded safety state.** If the NLP layer fails, latency spikes, or
  sensors transmit corrupted values, the engine degrades to deterministic rules
  with an explicit bedside alert rather than failing closed.

---

## 📚 Citations

The literature benchmarks referenced in Block 10 are **unverified** and marked as
such in the code. They were recalled during development and must be checked
against primary sources before being relied on.

Calibrated against published marginals from **PhysioNet MIMIC-IV-ED** and aligned
with the **Emergency Severity Index (ESI) Implementation Handbook**.

---

## 👥 Authors

Developed for the **Accenture Innovation Challenge 2026**, Round 2 — Problem
Track 2.

---

*Prototype. Not clinically validated. Not safe for patient care without
clinical, regulatory and information-governance review.*
