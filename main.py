"""
PatientTriage.ai - Main Demonstration Pipeline
==============================================
Accenture Innovation Challenge 2026 | Round 2 | Problem Track 2

Runs the entire 16-block pipeline sequentially:
- Trains ML model on outcome-corrected synthetic cohort
- Performs isotonic vector calibration & conformal prediction set estimation
- Evaluates against 20 benchmark edge cases
- Runs multi-model comparative ablation suite
- Conducts subgroup safety audit across age & presentation slices
- Simulates normal vs 3x surge hospital shifts
- Logs clinician override and verifies cryptographic SHA-256 audit chain
- Launches interactive Gradio dashboard UI
"""

from __future__ import annotations

import argparse
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from patienttriage import (
    EDGE_CASES,
    RANDOM_SEED,
    AgeBand,
    AuditTrail,
    ClinicalNLPExtractor,
    OrdinalConformal,
    TriageInferenceEngine,
    VectorCalibrator,
    expected_calibration_error,
    fit_model,
    generate_cohort,
    record_override,
    run_shift,
    subgroup_audit,
    triage_metrics,
    vital_reference_table,
)
from patienttriage.app import create_app
from patienttriage.limitations import print_gap_analysis
from patienttriage.ml_models import (
    COST_MATRIX,
    bayes_decision,
    featurize_frame,
    outcome_corrected_label,
)


def run_pipeline(launch_ui: bool = False, share_ui: bool = False):
    print("=" * 80)
    print("🏥 PatientTriage.ai - Emergency Department Triage Decision Support")
    print("   Accenture Innovation Challenge 2026 | Round 2 | Problem Track 2")
    print("=" * 80)

    # -----------------------------------------------------------------------
    # BLOCK 1: Physiological Age Bands & Normal Vital Reference Ranges
    # -----------------------------------------------------------------------
    print("\n[BLOCK 1] Normal Vital-Sign Ranges by Age Band (PALS/APLS Aligned)")
    ref_table = vital_reference_table()
    print(ref_table.to_string())

    # -----------------------------------------------------------------------
    # BLOCK 6: Generate Calibrated Synthetic Cohort
    # -----------------------------------------------------------------------
    print("\n[BLOCK 6] Generating Synthetic Patient Cohort (N=4,000)...")
    cohort = generate_cohort(4000, seed=20260821)
    cohort["corrected_esi"] = cohort.apply(outcome_corrected_label, axis=1)
    print(f"Cohort generated: {len(cohort)} records.")
    print("Distribution of Latent Ground Truth vs Human Nurse Labels:")
    mix_df = pd.DataFrame({
        "Latent True ESI": cohort["true_esi"].value_counts(normalize=True).sort_index().apply(lambda x: f"{x:.1%}"),
        "Nurse Triage ESI": cohort["nurse_esi"].value_counts(normalize=True).sort_index().apply(lambda x: f"{x:.1%}"),
        "Outcome-Corrected": cohort["corrected_esi"].value_counts(normalize=True).sort_index().apply(lambda x: f"{x:.1%}"),
    })
    print(mix_df.to_string())

    # -----------------------------------------------------------------------
    # BLOCK 7: Feature Engineering & Model Training
    # -----------------------------------------------------------------------
    print("\n[BLOCK 7] Featurizing cohort & fitting Gradient-Boosted Classifier...")
    extractor = ClinicalNLPExtractor()
    X, _ = featurize_frame(cohort, extractor)
    y_corr = cohort["corrected_esi"].to_numpy()
    y_true = cohort["true_esi"].to_numpy()
    y_nurse = cohort["nurse_esi"].to_numpy()

    idx_tr, idx_te = train_test_split(np.arange(len(cohort)), test_size=0.30, random_state=20260821, stratify=y_true)
    idx_tr, idx_cal = train_test_split(idx_tr, test_size=0.35, random_state=20260821, stratify=y_true[idx_tr])
    idx_iso, idx_conf = train_test_split(idx_cal, test_size=0.5, random_state=20260821, stratify=y_corr[idx_cal])

    model = fit_model(X[idx_tr], y_corr[idx_tr], acuity_weighting=True)
    print("Model trained successfully.")

    # -----------------------------------------------------------------------
    # BLOCK 8: Probability Calibration & Conformal Prediction
    # -----------------------------------------------------------------------
    print("\n[BLOCK 8] Calibrating Probabilities (Isotonic) & Fitting Conformal Quantiles...")
    calibrator = VectorCalibrator().fit(model.predict_proba(X[idx_iso]), y_corr[idx_iso])
    conformal = OrdinalConformal(alpha=0.07).fit(
        calibrator.transform(model.predict_proba(X[idx_conf])), y_corr[idx_conf]
    )

    raw_te_p = model.predict_proba(X[idx_te])
    cal_te_p = calibrator.transform(raw_te_p)
    sets_te = conformal.predict_set(cal_te_p)

    ece_before = expected_calibration_error(raw_te_p, y_corr[idx_te])
    ece_after = expected_calibration_error(cal_te_p, y_corr[idx_te])
    coverage = float(np.mean([y_corr[i] in s for i, s in zip(idx_te, sets_te)]))
    avg_set_size = float(np.mean([len(s) for s in sets_te]))

    print(f"  • Raw Expected Calibration Error (ECE):        {ece_before:.1%}")
    print(f"  • Calibrated Expected Calibration Error (ECE):   {ece_after:.1%}")
    print(f"  • Conformal Prediction Coverage (1 - α):       {coverage:.1%} (Target: ≥93.0%)")
    print(f"  • Mean Conformal Prediction Set Width:         {avg_set_size:.2f} ESI levels")

    # -----------------------------------------------------------------------
    # BLOCK 9: Build Inference Engine & Run 20 Edge Cases
    # -----------------------------------------------------------------------
    print("\n[BLOCK 9] Initializing End-to-End TriageInferenceEngine...")
    engine = TriageInferenceEngine(
        model=model,
        calibrator=calibrator,
        conformal=conformal,
        extractor=extractor,
        cost_matrix=COST_MATRIX,
    )

    print("\nEvaluating 20 Standardized Hackathon Benchmark Edge Cases:")
    edge_results = []
    for ec in EDGE_CASES:
        res = engine.score(ec)
        expected = ec["expected_esi"]
        assigned = int(res.esi_level)
        match = "✓ PASS" if assigned == expected else ("⚠ SAFE ESCALATION" if assigned < expected else "✗ FAIL UNDER-TRIAGE")
        edge_results.append({
            "Case ID": ec["case"][:32],
            "Expected": f"ESI-{expected}",
            "Assigned": f"ESI-{assigned}",
            "Confidence": f"{res.confidence:.0%}",
            "Conformal Set": str(res.conformal_set),
            "Status": match,
            "Latency": f"{res.latency_ms:.1f}ms",
        })
    print(pd.DataFrame(edge_results).to_string(index=False))

    # -----------------------------------------------------------------------
    # BLOCK 10: Comparative Multi-Model Evaluation Matrix
    # -----------------------------------------------------------------------
    print("\n[BLOCK 10] Comparative Evaluation Matrix on Held-Out Test Set (N=1,200):")
    preds_bayes = bayes_decision(cal_te_p, COST_MATRIX)
    metrics_model = triage_metrics(y_true[idx_te], preds_bayes, critical_outcome=cohort.iloc[idx_te]["critical_intervention"])
    metrics_nurse = triage_metrics(y_true[idx_te], y_nurse[idx_te], critical_outcome=cohort.iloc[idx_te]["critical_intervention"])

    comp_df = pd.DataFrame([
        {
            "Architecture": "Human Nurse Baseline",
            "Exact Acc": f"{metrics_nurse['exact_acc']:.1%}",
            "Crit. Under-Triage (CUT)": f"{metrics_nurse['critical_under_triage']:.1%}",
            "ESI 1/2 Sensitivity": f"{metrics_nurse['acute_sensitivity']:.1%}",
            "Over-Triage Rate": f"{metrics_nurse['over_triage_rate']:.1%}",
            "Mean Asymmetric Cost": f"{metrics_nurse['mean_asymmetric_cost']:.2f}",
            "Quadratic Kappa": f"{metrics_nurse['quadratic_kappa']:.3f}",
        },
        {
            "Architecture": "PatientTriage.ai (Hybrid + Calibrated Bayes)",
            "Exact Acc": f"{metrics_model['exact_acc']:.1%}",
            "Crit. Under-Triage (CUT)": f"{metrics_model['critical_under_triage']:.1%}",
            "ESI 1/2 Sensitivity": f"{metrics_model['acute_sensitivity']:.1%}",
            "Over-Triage Rate": f"{metrics_model['over_triage_rate']:.1%}",
            "Mean Asymmetric Cost": f"{metrics_model['mean_asymmetric_cost']:.2f}",
            "Quadratic Kappa": f"{metrics_model['quadratic_kappa']:.3f}",
        }
    ]).set_index("Architecture")
    print(comp_df.to_string())

    # -----------------------------------------------------------------------
    # BLOCK 11: Subgroup Safety & Demographic Fairness Audit
    # -----------------------------------------------------------------------
    print("\n[BLOCK 11] Demographic & Presentation Subgroup Safety Audit:")
    fairness_df = subgroup_audit(
        cohort.iloc[idx_te],
        y_true[idx_te],
        preds_bayes,
        y_nurse[idx_te]
    )
    print(fairness_df.to_string())

    # -----------------------------------------------------------------------
    # BLOCK 12: Normal vs 3x Surge Hospital Shift Simulation
    # -----------------------------------------------------------------------
    print("\n[BLOCK 12] Simulating Emergency Department Operations (Normal vs 3x Surge):")
    audit_trail = AuditTrail()
    shift_normal = run_shift(engine, n_patients=60, hours=8.0, surge=False, seed=42, audit_sink=audit_trail.append)
    shift_surge = run_shift(engine, n_patients=180, hours=8.0, surge=True, seed=42, audit_sink=audit_trail.append)

    shift_df = pd.DataFrame([
        {
            "Shift Scenario": "Normal Volume (60 arrivals / 8 hrs)",
            "Arrivals": shift_normal["n_patients"],
            "Patients Waiting": shift_normal["still_waiting"],
            "Mean Wait Time": f"{shift_normal['mean_wait_min']:.1f} min",
            "Max Wait Time": f"{shift_normal['max_wait_min']:.1f} min",
            "Queue Escalations": shift_normal["queue_escalations"],
            "P95 Inference Latency": f"{shift_normal['p95_latency_ms']:.1f} ms",
        },
        {
            "Shift Scenario": "Surge Load (3x Volume: 180 arrivals / 8 hrs)",
            "Arrivals": shift_surge["n_patients"],
            "Patients Waiting": shift_surge["still_waiting"],
            "Mean Wait Time": f"{shift_surge['mean_wait_min']:.1f} min",
            "Max Wait Time": f"{shift_surge['max_wait_min']:.1f} min",
            "Queue Escalations": shift_surge["queue_escalations"],
            "P95 Inference Latency": f"{shift_surge['p95_latency_ms']:.1f} ms",
        },
    ]).set_index("Shift Scenario")
    print(shift_df.to_string())

    # -----------------------------------------------------------------------
    # BLOCK 13: Clinician Override & Cryptographic SHA-256 Audit Trail
    # -----------------------------------------------------------------------
    print("\n[BLOCK 13] Capturing Clinician Override & Verifying Audit Hash Chain:")
    test_result = engine.score(EDGE_CASES[0])
    override_log = record_override(
        audit=audit_trail,
        result=test_result,
        new_esi=1,
        clinician_id="DR-CHEN-MD-8842",
        clinician_role="ATTENDING_EMERGENCY_PHYSICIAN",
        rationale="Patient appears pale, mottled, and exhibiting subtle signs of early decompensation despite mild complaint.",
        clinical_justification_category="CLINICAL_GESTALT"
    )
    print(f"Recorded Clinician Override Event. SHA-256 Hash: {override_log['audit_hash']}")

    is_valid, corrupted_seq = audit_trail.verify()
    print(f"Audit Trail Integrity Verification: {'✓ VALID (Tamper-evident SHA-256 chain intact)' if is_valid else f'✗ CORRUPTED at sequence {corrupted_seq}'}")
    print(f"Total cryptographic ledger entries: {len(audit_trail.entries)}")

    # -----------------------------------------------------------------------
    # BLOCK 15: Governance & Limitations Matrix
    # -----------------------------------------------------------------------
    print_gap_analysis()

    # -----------------------------------------------------------------------
    # BLOCK 16: Interactive UI Launch
    # -----------------------------------------------------------------------
    if launch_ui:
        print("\n[BLOCK 16] Launching Interactive Clinician Dashboard...")
        demo = create_app(engine)
        demo.launch(share=share_ui)
    else:
        print("\n[BLOCK 16] Interactive dashboard ready. Run with `--ui` to start web interface.")
    
    print("\n✓ Pipeline execution complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PatientTriage.ai Demonstration Runner")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio clinician web UI")
    parser.add_argument("--share", action="store_true", help="Generate public Gradio share link")
    args = parser.parse_args()

    run_pipeline(launch_ui=args.ui, share_ui=args.share)
