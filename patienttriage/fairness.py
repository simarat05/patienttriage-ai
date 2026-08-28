"""
Block 11: Subgroup Safety & Demographic Disparity Audit
=======================================================
Audits under-triage rates and critical misclassifications across protected
and vulnerable demographic and arrival subgroups:
- Age bands (Pediatric vs Adult vs Geriatric)
- Arrival modes (Walk-in vs Ambulance)
- Symptom presentation styles (Stoic / Mild self-report)
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def subgroup_audit(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_nurse: np.ndarray
) -> pd.DataFrame:
    """Audit under-triage rate disparities across demographic and presentation slices."""
    y_true, y_pred, y_nurse = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_nurse)

    slices: List[Tuple[str, np.ndarray]] = [
        ("Overall cohort", np.ones(len(df), dtype=bool)),
        ("Paediatric (<18y)", df["age_years"].to_numpy() < 18),
        ("Adult (18-64y)", (df["age_years"].to_numpy() >= 18) & (df["age_years"].to_numpy() < 65)),
        ("Geriatric (65+y)", df["age_years"].to_numpy() >= 65),
        ("Walk-in arrival", df["arrival_mode"].to_numpy() == "walk_in"),
        ("Ambulance arrival", df["arrival_mode"].to_numpy() == "ambulance"),
        ("Stoic (reports 'mild')", df["chief_complaint"].str.contains("mild", case=False).to_numpy()),
        ("Zero prior history", df["prior_visits"].apply(lambda v: len(v) == 0).to_numpy()),
    ]

    rows = []
    for label, mask in slices:
        n = int(mask.sum())
        if n == 0:
            continue
        t_slice, p_slice, nr_slice = y_true[mask], y_pred[mask], y_nurse[mask]

        # Under-triage on slice
        under_nurse = float(np.mean(t_slice < nr_slice))
        under_model = float(np.mean(t_slice < p_slice))

        # Critical under-triage (true ESI 1 or 2 called >= 3)
        crit_mask = t_slice <= 2
        cut_nurse = float(np.mean(nr_slice[crit_mask] >= 3)) if crit_mask.sum() > 0 else 0.0
        cut_model = float(np.mean(p_slice[crit_mask] >= 3)) if crit_mask.sum() > 0 else 0.0

        rows.append({
            "Subgroup Slice": label,
            "N": n,
            "Nurse Under-Triage": f"{under_nurse:.1%}",
            "Model Under-Triage": f"{under_model:.1%}",
            "Nurse CUT (ESI 1/2)": f"{cut_nurse:.1%}",
            "Model CUT (ESI 1/2)": f"{cut_model:.1%}",
            "CUT Reduction": f"{(cut_nurse - cut_model):.1%}",
        })

    return pd.DataFrame(rows).set_index("Subgroup Slice")
