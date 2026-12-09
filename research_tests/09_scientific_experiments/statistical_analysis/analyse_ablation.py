"""Read-Only Component Ablation Analyzer (`analyse_ablation.py`)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
import numpy as np

from common.confidence_intervals import pooled_binomial_descriptive_ci


def analyse_ablation_from_trials(trial_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize EXP-06 component ablation arms strictly from archived raw trial rows."""
    rows = [r for r in trial_rows if r.get("experiment_id") == "EXP-06"]
    arm_order = ("C0_static", "A1_v1_isotropic", "C1_adaptive_v2", "C2_calibrated_v2", "A4_oracle")
    arm_summaries: List[Dict[str, Any]] = []
    for arm in arm_order:
        sub = [r for r in rows if r.get("arm") == arm]
        if not sub:
            continue
        shots = sum(int(r["shot_count"]) for r in sub)
        fails = sum(int(r["logical_failures"]) for r in sub)
        arm_summaries.append(
            {
                "arm": arm,
                "independent_units": len(sub),
                "total_shots": shots,
                "total_logical_failures": fails,
                "trajectory_mean_ler": float(np.mean([r["ler"] for r in sub])),
                "trajectory_sd_ler": float(np.std([r["ler"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0,
                "pooled_descriptive_ci95": pooled_binomial_descriptive_ci(fails, shots),
                "mean_wall_time_ms": float(np.mean([r["wall_time_ms"] for r in sub])),
            }
        )
    return {"experiment_id": "EXP-06", "arms": arm_summaries}
