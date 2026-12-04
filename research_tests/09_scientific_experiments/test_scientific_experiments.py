"""Category 09: Controlled Scientific Experiments & Ablation Gates (`09_scientific_experiments`)."""

from __future__ import annotations

import json
import os
import pytest

from common.paths import RESEARCH_ROOT


@pytest.mark.scientific
@pytest.mark.publication
def test_scientific_campaign_all_experiments_present_and_verified() -> None:
    """Verify EXP-01..EXP-11 archived outputs satisfy matched gates without launching silent campaigns."""
    summary_path = RESEARCH_ROOT / "results" / "json" / "scientific_campaign_summary.json"
    raw_path = RESEARCH_ROOT / "results" / "raw" / "scientific_campaign_trials.jsonl"
    assert summary_path.is_file(), f"Missing {summary_path}; run run_scientific_campaign.py explicitly first."
    assert raw_path.is_file(), f"Missing {raw_path}; run run_scientific_campaign.py explicitly first."

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    prov = summary["provenance"]
    assert prov["git_commit"] != "unknown" and len(prov["git_commit"]) == 40
    exps = summary["experiments"]
    for eid in ("EXP-01", "EXP-02", "EXP-03", "EXP-04", "EXP-05", "EXP-06", "EXP-07", "EXP-08", "EXP-09", "EXP-10", "EXP-11"):
        assert eid in exps, f"Missing {eid}"

    # EXP-01: Stationary control does not regress severely
    e1 = exps["EXP-01"]["arms"]
    assert e1["C2_calibrated_v2"]["ler"] <= e1["C0_static"]["ler"] + 0.005

    # EXP-02: Non-stationary regime drift improves over static baseline with p_holm < 0.05
    e2_cmp = exps["EXP-02"]["comparisons"]["C2_vs_C0"]
    assert e2_cmp["mean_delta_ler"] > 0.0
    assert e2_cmp["p_holm_adjusted"] < 0.05

    # EXP-03: Correlated hot-pair adaptation improvement (rho=0.12)
    e3_cmp = exps["EXP-03"]["comparisons"]["C2_vs_C0"]
    assert e3_cmp["mean_delta_ler"] > 0.0
    assert e3_cmp["p_holm_adjusted"] < 0.05

    # EXP-05: Calibration budget sweep shows >= 256 shots improves over 0-shot baseline and static
    b0 = exps["EXP-05"]["budget_sweep"]["0"]
    b256 = exps["EXP-05"]["budget_sweep"]["256"]
    assert b256["c2_calibrated_arm"]["ler"] < b256["c0_static_arm"]["ler"]
    assert b256["c2_calibrated_arm"]["ler"] < b0["c2_calibrated_arm"]["ler"]
    assert b256["c2_vs_c0"]["mean_delta_ler"] > 0.0

    # EXP-06: Component ablation — calibrated V2 outperforms V1 isotropic and C0 static
    e6_arms = exps["EXP-06"]["arms"]
    assert e6_arms["C2_calibrated_v2"]["ler"] < e6_arms["C0_static"]["ler"]
    assert e6_arms["C2_calibrated_v2"]["ler"] < e6_arms["A1_v1_isotropic"]["ler"]

    # EXP-07: Live C++ daemon fast-path non-blocking & full commit reconciliation for BOTH nominal and burst
    for sub_tag in ("nominal_stream", "burst_stress"):
        sub = exps["EXP-07"][sub_tag]
        assert sub["used_v2_controller"] is True
        assert sub["observation_dimension"] == 82
        assert sub["calibration_shots"] == 256
        assert sub["commit_request_count"] > 0
        assert sub["commit_ack_count"] == sub["commit_request_count"]
        assert sub["epoch_commit_reconciled"] is True, f"EXP-07 {sub_tag} unreconciled!"
        assert sub["hal_rejected_transactions"] == 0
        assert sub["bridge_rejected_transactions"] == 0
        assert sub["dropped_events"] == 0
        assert float(sub["bp_core_cycles_mean"]) <= 45.0

    # EXP-08: Guards & abrupt switch resilience
    e8 = exps["EXP-08"]
    assert e8["guard_verification"]["eval_leakage_rejected"] is True
    assert e8["guard_verification"]["stale_projection_rejected"] is True

    # EXP-09 hot-single adverse control does not collapse significantly below C0
    e9 = exps["EXP-09"]["arms"]
    assert e9["C2_calibrated_v2"]["ler"] <= e9["C0_static"]["ler"] + 0.015

    # EXP-11 long-duration 16384-round stability (N=24 confirmatory)
    e11 = exps["EXP-11"]["arms"]
    assert e11["C2_calibrated_v2"]["total_shots"] == 24 * 16384
    assert e11["C2_calibrated_v2"]["ler"] < e11["C0_static"]["ler"]
    assert exps["EXP-11"]["comparisons"]["C2_vs_C0"]["p_holm_adjusted"] < 0.05

    soak_p = RESEARCH_ROOT / "results" / "json" / "long_horizon_soak_summary.json"
    if soak_p.is_file() or os.environ.get("AVID_REQUIRE_LONG_SOAK", "0") == "1":
        assert soak_p.is_file(), f"Missing {soak_p}"
        soak = json.loads(soak_p.read_text(encoding="utf-8"))
        assert soak["all_invariants_passed"] is True
        assert soak["reconciled_segments"] == soak["total_segments"] >= 6
        assert soak["bridge_rejected_transactions"] == 0
        assert soak["cumulative_dropped_events"] == 0
        if os.environ.get("AVID_REQUIRE_LONG_SOAK", "0") == "1":
            assert float(soak["elapsed_seconds"]) >= 1800.0
