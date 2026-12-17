"""Nested tests validating WP1 covariance deliverables under dataset/wp1_covariance/."""

from __future__ import annotations

import json
import math
from pathlib import Path

WP1_DIR = Path(__file__).resolve().parent.parent


def test_wp1_artifacts_and_logs_exist() -> None:
    assert (WP1_DIR / "results" / "wp1_covariance_summary.json").is_file()
    assert (WP1_DIR / "results" / "wp1_parameter_diagnostics.csv").is_file()
    assert (WP1_DIR / "logs" / "wp1_covariance.log").is_file()
    for fig_name in (
        "fig_wp1_feature_corr_and_mi.png",
        "fig_wp1_xz_and_temporal_dynamics.png",
        "fig_wp1_param_cov_and_fim.png",
    ):
        fig = WP1_DIR / "plots" / fig_name
        assert fig.is_file() and fig.stat().st_size > 10000


def test_wp1_covariance_temporal_and_xz_metrics_valid() -> None:
    summary = json.loads((WP1_DIR / "results" / "wp1_covariance_summary.json").read_text(encoding="utf-8"))
    sp = summary["structural_profile"]
    assert sp["independent_trajectories"] == 48
    assert sp["total_records_shots"] >= 48 * 4096

    bcov = summary["binary_syndrome_cov"]
    ocov = summary["epoch_obs82_cov"]
    assert bcov["is_binary"] is True
    assert math.isfinite(bcov["cov09_vif_max"]) and bcov["cov09_vif_max"] >= 1.0
    assert 0.0 <= ocov["cov10_ledoit_wolf_shrinkage"] <= 1.0
    assert ocov["cov08_condition_number_lw"] <= ocov["cov08_condition_number_sample"]

    for sc in ("stationary", "correlated", "burst", "drifting"):
        assert sc in summary["xz_dependency_by_scenario"]
        assert sc in summary["temporal_by_scenario"]
        assert "causal" in summary["xz_dependency_by_scenario"][sc]["interpretation_note"].lower() or "physical" in summary["xz_dependency_by_scenario"][sc]["interpretation_note"].lower()

    burst_cp = summary["temporal_by_scenario"]["burst"]["tmp05_best_2cp"]
    assert 1 <= burst_cp["t1"] < burst_cp["t2"] <= 15
    assert summary["parameter_covariance"]["jacobian_rank_gt_1e8"] >= 9
