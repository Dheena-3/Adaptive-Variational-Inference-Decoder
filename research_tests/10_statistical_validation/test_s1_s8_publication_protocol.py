"""Contract & Acceptance Tests for S1-S8 Statistical Publication Acceptance Protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pytest

from common.paths import RESEARCH_ROOT
from common.publication_stats import (
    binary_calibration_metrics,
    hierarchical_binomial_glmm_sensitivity,
    leave_one_trajectory_out_influence,
    paired_sign_flip_permutation_test,
    prospective_power_simulation,
    tost_equivalence_test,
)


@pytest.mark.contract
def test_s1_to_s8_statistical_primitives() -> None:
    """Verify power curve, permutation, LOO, GLMM, TOST, and binary calibration contracts."""
    rng = np.random.default_rng(123)
    dev_map = {
        f"EXP-{k}": (0.02 + rng.normal(0.0, 0.004, size=24)).tolist()
        for k in range(1, 4)
    }
    pwr = prospective_power_simulation(
        dev_map,
        sesoi_abs_ler=0.008,
        n_grid=(24, 48),
        n_sim=1000,
        alpha=0.05,
        seed=2026,
    )
    assert len(pwr["power_curve"]) == 2
    assert pwr["power_curve"][1]["sesoi_min_endpoint_power"] >= 0.90

    c0 = [0.10 + 0.002 * i for i in range(20)]
    c2 = [0.06 + 0.001 * i for i in range(20)]
    perm = paired_sign_flip_permutation_test([b - a for a, b in zip(c0, c2)], n_permutations=2000)
    assert perm["p_value"] < 0.01

    loo = leave_one_trajectory_out_influence(c0, c2)
    assert loo["no_single_trajectory_reversal"] is True
    assert loo["all_loo_significant_05"] is True

    glmm = hierarchical_binomial_glmm_sensitivity(
        [100] * 10, [1000] * 10, [50] * 10, [1000] * 10
    )
    assert glmm["beta_1_treatment_log_odds"] < 0.0
    assert glmm["p_value_glmm"] < 1e-4

    eq_pass = tost_equivalence_test(rng.normal(0.0, 0.002, size=48), delta=0.004)
    assert eq_pass["equivalent"] is True and eq_pass["status"] == "equivalent"

    eq_under = tost_equivalence_test(rng.normal(0.0, 0.025, size=10), delta=0.004)
    assert eq_under["equivalent"] is False
    assert eq_under["status"] == "inconclusive_underpowered"

    probs = np.clip(np.linspace(0.05, 0.45, 200), 1e-4, 1 - 1e-4)
    ys = (rng.random(200) < probs).astype(int)
    cal = binary_calibration_metrics(probs, ys)
    assert 0.0 < cal["brier_score"] < 0.30
    assert cal["calibration_slope"] > 0.0


@pytest.mark.scientific
@pytest.mark.publication
def test_s1_to_s8_protocol_deliverables_verified() -> None:
    """Verify archived S1-S8 protocol outputs, disjoint confirmatory seeds, and dual figures."""
    results_dir = RESEARCH_ROOT / "results"
    summary_p = results_dir / "json" / "s1_to_s8_protocol_summary.json"
    pwr_p = results_dir / "json" / "sample_size_power_analysis.json"
    pwr_csv = results_dir / "tables" / "power_vs_trajectory_count.csv"
    seed_p = results_dir / "manifests" / "confirmatory_seed_manifest.json"
    tost_p = results_dir / "json" / "s3_tost_equivalence.json"
    rec_p = results_dir / "json" / "s4_per_parameter_recovery.json"
    mis_p = results_dir / "json" / "s5_misspecification_matrix.json"
    rep_p = results_dir / "reports" / "AVID_Statistical_Acceptance_Report.md"

    for req in (summary_p, pwr_p, pwr_csv, seed_p, tost_p, rec_p, mis_p, rep_p):
        assert req.is_file() and req.stat().st_size > 100, f"Missing protocol artifact: {req}"

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    seed_manifest = json.loads(seed_p.read_text(encoding="utf-8"))
    rec = json.loads(rec_p.read_text(encoding="utf-8"))

    assert seed_manifest["disjoint_verified"] is True
    assert seed_manifest["confirmatory_seed_start"] > seed_manifest["max_development_seed"]
    assert len(rec["aggregate_parameters_21"]) == 21
    assert rec["identifiable_count"] < 21 and rec["nullspace_count"] > 0
    assert summary["all_propositions_passed"] is True
    for fig_stem in ("fig07_s1_power_and_s2_sensitivity", "fig08_s4_parameter_recovery_and_s5_matrix"):
        assert (results_dir / "plots" / f"{fig_stem}.png").is_file()
        assert (results_dir / "plots" / f"{fig_stem}.pdf").is_file()
