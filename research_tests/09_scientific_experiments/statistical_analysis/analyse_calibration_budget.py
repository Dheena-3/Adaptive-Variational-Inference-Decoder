"""Read-Only Calibration Shot-Budget Curve Analyzer (`analyse_calibration_budget.py`)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
import numpy as np

from common.confidence_intervals import pooled_binomial_descriptive_ci
from common.paired_trials import align_paired_trial_records


def analyse_calibration_budget_from_trials(trial_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize EXP-05 shot budget progression from archived raw trial rows."""
    budgets = (0, 64, 128, 256, 512, 1024)
    curve: List[Dict[str, Any]] = []
    for b in budgets:
        exp_id = f"EXP-05_shots_{b}"
        rows_b = [r for r in trial_rows if r.get("experiment_id") == exp_id]
        if not rows_b:
            continue
        aligned_c0, aligned_c2, _ = align_paired_trial_records(
            rows_b,
            experiment_id=exp_id,
            control_arm="C0_static",
            treatment_arm="C2_calibrated_v2",
            check_identical_checkpoint=False,
            check_identical_config=False,
        )
        shots = sum(int(r["shot_count"]) for r in aligned_c2)
        fails = sum(int(r["logical_failures"]) for r in aligned_c2)
        cal_ms = [float(r.get("calibration_elapsed_ms", 0.0)) for r in aligned_c2]
        rmse = [float(r.get("estimator_rmse", 0.0)) for r in aligned_c2]
        curve.append(
            {
                "shot_budget": b,
                "independent_units": len(aligned_c2),
                "c0_static_ler": float(np.mean([r["ler"] for r in aligned_c0])),
                "c2_calibrated_ler": float(np.mean([r["ler"] for r in aligned_c2])),
                "pooled_descriptive_ci95": pooled_binomial_descriptive_ci(fails, shots),
                "mean_calibration_elapsed_ms": float(np.mean(cal_ms)),
                "mean_estimator_rmse": float(np.mean(rmse)),
            }
        )
    return {"experiment_id": "EXP-05", "budgets": curve}
