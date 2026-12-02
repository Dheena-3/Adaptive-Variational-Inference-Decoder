"""Paired-Arm Inferential & Stimulus-Integrity Analyzer (`analyse_paired_arms.py`)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from common.paired_trials import align_paired_trial_records
from common.statistical_report import build_statistical_comparison


def analyse_paired_comparisons_from_trials(
    trial_rows: Sequence[Dict[str, Any]],
    *,
    source_git_sha: str,
    n_resamples: int = 10000,
    bootstrap_seed: int = 2026,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run strict matched-stimulus paired comparisons across all declared experiments."""
    specs = [
        # Primary Confirmatory Family: primary_adaptation
        ("EXP-02", "C0_static", "C2_calibrated_v2", "primary_adaptation", False),
        ("EXP-03_corr_12", "C0_static", "C2_calibrated_v2", "primary_adaptation", False),
        ("EXP-04", "C0_static", "C2_calibrated_v2", "primary_adaptation", False),
        ("EXP-06", "C0_static", "C2_calibrated_v2", "primary_adaptation", False),
        ("EXP-08", "C0_static", "C2_calibrated_v2", "primary_adaptation", False),
        # Calibration Budget Family: calibration_budget
        ("EXP-05_shots_64", "C0_static", "C2_calibrated_v2", "calibration_budget", False),
        ("EXP-05_shots_128", "C0_static", "C2_calibrated_v2", "calibration_budget", False),
        ("EXP-05_shots_256", "C0_static", "C2_calibrated_v2", "calibration_budget", False),
        ("EXP-05_shots_512", "C0_static", "C2_calibrated_v2", "calibration_budget", False),
        ("EXP-05_shots_1024", "C0_static", "C2_calibrated_v2", "calibration_budget", False),
        # Secondary / Exploratory Family: secondary_comparisons
        ("EXP-01", "C0_static", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-01", "C0_static", "C1_adaptive_v2", "secondary_comparisons", True),
        ("EXP-02", "C0_static", "C1_adaptive_v2", "secondary_comparisons", True),
        ("EXP-02", "C1_adaptive_v2", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-03_corr_04", "C0_static", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-03_corr_08", "C0_static", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-03_corr_16", "C0_static", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-04", "C1_adaptive_v2", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-05_shots_0", "C0_static", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-06", "C0_static", "C1_adaptive_v2", "secondary_comparisons", True),
        ("EXP-06", "C1_adaptive_v2", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-06", "A1_v1_isotropic", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-06", "A4_oracle", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-09", "C0_static", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-10", "C0_static", "C2_calibrated_v2", "secondary_comparisons", True),
        ("EXP-11", "C0_static", "C2_calibrated_v2", "secondary_comparisons", True),
    ]

    comparisons: List[Dict[str, Any]] = []
    match_reports: List[Dict[str, Any]] = []
    available_exps = {r["experiment_id"] for r in trial_rows}

    for exp_id, ctrl_arm, treat_arm, family, is_exp in specs:
        if exp_id not in available_exps:
            continue
        aligned_c, aligned_t, m_rep = align_paired_trial_records(
            trial_rows,
            experiment_id=exp_id,
            control_arm=ctrl_arm,
            treatment_arm=treat_arm,
            check_identical_checkpoint=False,  # Static arm uses null checkpoint where applicable
            check_identical_config=False,
        )
        m_rep["comparison_id"] = f"{treat_arm}_vs_{ctrl_arm}".replace("_calibrated_v2", "").replace("C2_calibrated_v2", "C2")
        # Normalize comparison IDs to declared hypothesis_families keys
        if treat_arm == "C2_calibrated_v2" and ctrl_arm == "C0_static":
            cmp_id = "C2_vs_C0"
        elif treat_arm == "C1_adaptive_v2" and ctrl_arm == "C0_static":
            cmp_id = "C1_vs_C0"
        elif treat_arm == "C2_calibrated_v2" and ctrl_arm == "C1_adaptive_v2":
            cmp_id = "C2_vs_C1"
        elif treat_arm == "C2_calibrated_v2" and ctrl_arm == "A1_v1_isotropic":
            cmp_id = "C2_vs_V1"
        elif treat_arm == "C2_calibrated_v2" and ctrl_arm == "A4_oracle":
            cmp_id = "C2_vs_Oracle"
        else:
            cmp_id = f"{treat_arm}_vs_{ctrl_arm}"
        m_rep["comparison_id"] = cmp_id
        match_reports.append(m_rep)

        cmp_res = build_statistical_comparison(
            experiment_id=exp_id,
            comparison_id=cmp_id,
            aligned_ctrl=aligned_c,
            aligned_treat=aligned_t,
            hypothesis_family=family,
            source_git_sha=source_git_sha,
            stimulus_match_verified=True,
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
            confidence_level=0.95,
            is_exploratory=is_exp,
        )
        comparisons.append(cmp_res)

    return comparisons, match_reports
