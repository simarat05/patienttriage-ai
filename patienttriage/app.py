"""
Block 16: Interactive Clinician Dashboard & Gradio Web Application
==================================================================
Provides an intuitive, web-based triage assessment interface designed for
emergency triage nurses and attending clinicians.
Renders real-time ESI cards, confidence gauges, conformal sets, driver features,
and clinical warning alerts.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .age_bands import (
    REASSESS_INTERVAL_MINUTES,
    SAFE_WAIT_MINUTES,
    ESILevel,
)
from .engine import TriageInferenceEngine
from .models import TriageEngineError

ESI_STYLE: Dict[int, Tuple[str, str, str]] = {
    1: ("#b91c1c", "IMMEDIATE", "Resuscitation Required Immediately"),
    2: ("#ea580c", "EMERGENT", "High Risk / Severe Pain / Cannot Wait"),
    3: ("#ca8a04", "URGENT", "Stable; >= 2 Resources Predicted"),
    4: ("#16a34a", "LESS URGENT", "Stable; 1 Resource Predicted"),
    5: ("#2563eb", "NON-URGENT", "Stable; 0 Resources Predicted"),
}

PRESETS: Dict[str, Optional[Tuple]] = {
    "Select a preset or enter manually...": None,
    "Occult Shock (Stoic / Mild Report)": (
        72, "mild ankle pain after a fall", "walk_in",
        142, 24, 88, 89, 37.1, 15, 3, False
    ),
    "Isolated Hypoxia (Normal Vitals)": (
        45, "feeling a bit breathless", "walk_in",
        78, 18, 122, 82, 37.0, 15, 2, False
    ),
    "Paediatric Febrile Infant (3 mo)": (
        0.25, "fever and fussy", "walk_in",
        165, 48, 82, 97, 38.5, 15, 5, False
    ),
    "Geriatric Fever (75 yo)": (
        75, "fever and cough for a week", "walk_in",
        92, 20, 128, 95, 38.5, 15, 4, False
    ),
    "Faulty Sensor (SpO2 reads 300)": (
        60, "shortness of breath", "ambulance",
        108, 26, 132, 300, 37.4, 15, 6, False
    ),
    "Zero Vitals Intake (Unmeasured)": (
        38, "abdominal pain for two days", "walk_in",
        None, None, None, None, None, None, None, False
    ),
    "Negated Red Flag ('denies chest pain')": (
        29, "ankle sprain, denies chest pain or shortness of breath", "walk_in",
        76, 16, 118, 99, 36.8, 15, 4, False
    ),
    "Immunocompromised Oncology Fever": (
        58, "fever and feeling tired", "walk_in",
        98, 18, 116, 96, 38.2, 15, 3, True
    ),
    "Routine Suture Removal": (
        27, "suture removal", "walk_in",
        68, 14, 114, 100, 36.7, 15, 0, False
    ),
}


def build_triage_card(result, wait_limit: int, interval: int) -> str:
    """Render HTML clinician card for the triage assessment."""
    lvl = int(result.esi_level)
    colour, label, meaning = ESI_STYLE[lvl]
    wait_txt = "IMMEDIATELY" if wait_limit == 0 else f"within {wait_limit} minutes"

    drivers = "".join(
        f"<li style='margin:4px 0'><code>{k}</code>: &nbsp;<b>{v}</b></li>"
        for k, v in list(result.feature_contributions.items())[:6]
    ) or "<li>Normal baseline parameters</li>"

    warn = ""
    if result.needs_review:
        bits = []
        if result.escalation_reason:
            bits.append(f"<b>Escalation Trigger:</b> {result.escalation_reason}")
        if result.contradiction_flag:
            bits.append("<b>Clinical Contradiction:</b> Self-reported severity conflicts with monitor physiology.")
        if result.data_quality.dropped_channels:
            bits.append("<b>Dropped Faulty Channels:</b> " + ", ".join(result.data_quality.dropped_channels.keys()))
        if result.data_quality.missing_core:
            bits.append(f"<b>Incomplete Intake:</b> {len(result.data_quality.missing_core)} of 5 core vitals missing.")
        warn = (
            "<div style='background:#fffbeb;border-left:4px solid #f59e0b;padding:12px;"
            "margin:14px 0;border-radius:4px;color:#92400e;font-size:14px;line-height:1.5'>"
            "<div style='font-weight:700;font-size:15px;margin-bottom:4px;'>CLINICAL REVIEW REQUIRED</div>"
            + "<br>".join(bits)
            + "</div>"
        )

    conformal_str = ", ".join(f"ESI-{c}" for c in result.conformal_set)

    card = f"""
<div style="font-family:system-ui, -apple-system, sans-serif; max-width:680px; box-shadow:0 4px 12px rgba(0,0,0,0.08); border-radius:8px; overflow:hidden;">
  <div style="background:{colour}; color:white; padding:20px 24px;">
    <div style="font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:0.08em; opacity:0.9">TRIAGE ACUITY RECOMMENDATION</div>
    <div style="font-size:36px; font-weight:800; margin:4px 0; line-height:1.1">ESI-{lvl} &nbsp;{label}</div>
    <div style="font-size:15px; font-weight:500; opacity:0.95">Target Physician Evaluation: <b>{wait_txt}</b> &nbsp;•&nbsp; {meaning}</div>
  </div>
  <div style="background:#ffffff; border:1px solid #e5e7eb; border-top:none; padding:20px 24px;">
    {warn}
    <div style="font-weight:700; font-size:15px; color:#1f2937; margin-bottom:8px">Primary Clinical Drivers:</div>
    <ul style="margin:0 0 16px 20px; padding:0; font-size:14px; color:#374151;">{drivers}</ul>
    
    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:12px; background:#f9fafb; padding:12px 16px; border-radius:6px; font-size:13px; color:#4b5563; margin-bottom:16px;">
      <div>Confidence Score: <b style="color:#111827">{result.confidence:.0%}</b></div>
      <div>Conformal Safety Set: <b style="color:#111827">[{conformal_str}]</b></div>
      <div>Serial Re-check Interval: <b style="color:#111827">{interval} min</b></div>
      <div>Inference Latency: <b style="color:#111827">{result.latency_ms:.1f} ms</b></div>
      <div>Deterministic Floor: <b style="color:#111827">ESI-{int(result.rule_layer_esi)}</b></div>
      <div>ML Bayes Layer: <b style="color:#111827">ESI-{int(result.learned_layer_esi)}</b></div>
    </div>
    
    <div style="font-size:12px; color:#6b7280; border-top:1px solid #f3f4f6; padding-top:10px; line-height:1.4">
      <b>Clinical Governance Note:</b> Software as a Medical Device (SaMD) advisory support. Triage decision remains with the licensed clinician. Clinicians may override this assessment at any time via the audit console.
    </div>
  </div>
</div>
"""
    return card


def create_app(engine: TriageInferenceEngine):
    """Construct Gradio user interface instance."""
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("Gradio is required for the web UI. Install with `pip install gradio`.")

    def run_assessment(preset, age, complaint, arrival, hr, rr, sbp, spo2, temp, gcs, pain, immuno):
        if preset and PRESETS.get(preset):
            age, complaint, arrival, hr, rr, sbp, spo2, temp, gcs, pain, immuno = PRESETS[preset]

        try:
            r = engine.score({
                "patient_id": "DEMO-USER",
                "age_years": age,
                "chief_complaint": complaint or "",
                "arrival_mode": arrival,
                "immunocompromised": bool(immuno),
                "vitals": {
                    "heart_rate": hr,
                    "resp_rate": rr,
                    "sbp": sbp,
                    "spo2": spo2,
                    "temp_c": temp,
                    "gcs": gcs,
                    "pain_score": pain
                },
            })
        except TriageEngineError as exc:
            return f"<div style='padding:16px;background:#fee2e2;color:#991b1b;border-radius:6px'><b>Ingestion Error:</b> {exc}</div>", ""

        wait = SAFE_WAIT_MINUTES[r.esi_level]
        interval = REASSESS_INTERVAL_MINUTES[r.esi_level]
        card = build_triage_card(r, wait, interval)
        return card, r.rationale

    with gr.Blocks(title="PatientTriage.ai Dashboard", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🏥 PatientTriage.ai\n"
            "### AI-Assisted Emergency Department Triage Decision Support\n"
            "Accenture Innovation Challenge 2026 | Problem Track 2: PatientTriage.ai\n\n"
            "*Select an illustrative clinical scenario from the dropdown below or enter custom intake parameters.*"
        )

        preset_dd = gr.Dropdown(
            choices=list(PRESETS.keys()),
            value="Occult Shock (Stoic / Mild Report)",
            label="Load Clinical Preset Scenario"
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Patient Information & Narrative")
                age_in = gr.Number(72, label="Age in Years (e.g. 0.25 for 3-month-old infant)")
                complaint_in = gr.Textbox("mild ankle pain after a fall", label="Chief Complaint Free Text", lines=2)
                arrival_in = gr.Radio(["walk_in", "ambulance", "police", "transfer"], value="walk_in", label="Arrival Mode")
                immuno_in = gr.Checkbox(False, label="Immunocompromised / Active Chemotherapy")

            with gr.Column():
                gr.Markdown("#### Vital Signs & Physiological Measurements (Leave blank if unmeasured)")
                hr_in = gr.Number(142, label="Heart Rate (bpm)")
                rr_in = gr.Number(24, label="Respiratory Rate (breaths/min)")
                sbp_in = gr.Number(88, label="Systolic BP (mmHg)")
                spo2_in = gr.Number(89, label="Oxygen Saturation SpO2 (%)")
                temp_in = gr.Number(37.1, label="Temperature (°C)")
                gcs_in = gr.Number(15, label="Glasgow Coma Scale GCS (3-15)")
                pain_in = gr.Number(3, label="Pain Score (0-10 NRS)")

        assess_btn = gr.Button("Assess Patient Acuity", variant="primary", size="lg")
        out_html = gr.HTML()
        with gr.Accordion("Complete Decision Logic & Audit Rationale", open=False):
            raw_txt = gr.Textbox(label="System Trace Logs", lines=4)

        inputs = [preset_dd, age_in, complaint_in, arrival_in, hr_in, rr_in, sbp_in, spo2_in, temp_in, gcs_in, pain_in, immuno_in]
        assess_btn.click(run_assessment, inputs, [out_html, raw_txt])
        demo.load(run_assessment, inputs, [out_html, raw_txt])

    return demo
