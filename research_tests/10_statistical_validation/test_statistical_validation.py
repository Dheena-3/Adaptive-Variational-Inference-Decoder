"""Category 10: Statistical Methodology, Paired Hypothesis & Holm-Bonferroni Validation (`10_statistical_validation`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

from common.paths import RESEARCH_ROOT
from common.stats_utils import (
    clopper_pearson_ci,
    compute_paired_ler_ci_and_tests,
    holm_bonferroni_adjust,
    mean_and_ci95,
)


@pytest.mark.contract
def test_statistical_utilities_properties_and_invariants() -> None:
    """Verify Clopper-Pearson exact binomial bounds, paired tests, and Holm-Bonferroni step-down."""
    cp0 = clopper_pearson_ci(0, 1000)
    assert cp0["rate"] == 0.0
    assert cp0["ci95_low"] == 0.0
    assert 0.0 < cp0["ci95_high"] < 0.005

    cp = clopper_pearson_ci(25, 1000)
    assert abs(cp["rate"] - 0.025) < 1e-12
    assert 0.01 < cp["ci95_low"] < cp["rate"] < cp["ci95_high"] < 0.05

    # Null hypothesis (identical paired arrays) -> non-significant
    null_stats = compute_paired_ler_ci_and_tests([0.02] * 12, [0.02] * 12)
    assert null_stats["mean_delta_ler"] == 0.0
    assert null_stats["p_value_paired_t"] == 1.0
    assert null_stats["significant_improvement_95pct"] is False

    # Strict improvement across n=12 paired seeds -> positive CI & p < 0.05
    base = [0.050 + 0.001 * i for i in range(12)]
    cand = [0.028 + 0.0005 * i for i in range(12)]
    sig_stats = compute_paired_ler_ci_and_tests(base, cand)
    assert sig_stats["mean_delta_ler"] > 0.0
    assert sig_stats["boot_ci95_low"] > 0.0
    assert sig_stats["p_value_paired_t"] < 1e-4
    assert sig_stats["p_value_wilcoxon"] < 0.01
    assert sig_stats["significant_improvement_95pct"] is True

    # Holm-Bonferroni monotonicity & step-down exact scaling
    raw_p = [0.002, 0.04, 0.012, 0.25]
    adj_p = holm_bonferroni_adjust(raw_p)
    assert len(adj_p) == 4
    assert abs(adj_p[0] - 0.008) < 1e-12
    assert abs(adj_p[2] - 0.036) < 1e-12
    assert abs(adj_p[1] - 0.080) < 1e-12
    assert abs(adj_p[3] - 0.250) < 1e-12
    assert all(adj >= r for adj, r in zip(adj_p, raw_p))


@pytest.mark.scientific
@pytest.mark.publication
def test_published_scientific_statistics_integrity() -> None:
    """Audit all reported metrics in scientific_campaign_summary.json for exact CI/p/denominator hygiene."""
    summary_path = RESEARCH_ROOT / "results" / "json" / "scientific_campaign_summary.json"
    assert summary_path.is_file(), f"Missing {summary_path}; run run_scientific_campaign.py first."
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    exps = data["experiments"]
    assert isinstance(exps, dict) and len(exps) >= 8

    for exp_id, rec in exps.items():
        if "comparisons" in rec:
            for cmp_name, cmp_obj in rec["comparisons"].items():
                for k, v in cmp_obj.items():
                    if isinstance(v, float):
                        assert math.isfinite(v), f"Non-finite value in {exp_id}.{cmp_name}.{k}"
                if "p_value_paired_t" in cmp_obj:
                    assert 0.0 <= float(cmp_obj["p_value_paired_t"]) <= 1.0
                if "p_value_wilcoxon" in cmp_obj:
                    assert 0.0 <= float(cmp_obj["p_value_wilcoxon"]) <= 1.0
                if "p_holm_adjusted" in cmp_obj:
                    assert 0.0 <= float(cmp_obj["p_holm_adjusted"]) <= 1.0
                    assert float(cmp_obj["p_holm_adjusted"]) >= float(cmp_obj["p_value_wilcoxon"]) - 1e-12
                if "boot_ci95_low" in cmp_obj and "boot_ci95_high" in cmp_obj:
                    assert float(cmp_obj["boot_ci95_low"]) <= float(cmp_obj["boot_ci95_high"])
        if "arms" in rec:
            for arm_name, arm_obj in rec["arms"].items():
                shots = int(arm_obj["total_shots"])
                fails = int(arm_obj["total_logical_failures"])
                ler = float(arm_obj["ler"])
                assert shots > 0, f"{exp_id}.{arm_name} has zero shots"
                assert 0 <= fails <= shots
                assert abs(ler - (fails / float(shots))) < 1e-9
                cp = clopper_pearson_ci(fails, shots)
                assert float(arm_obj["ler_ci95_low"]) <= ler <= float(arm_obj["ler_ci95_high"])
                assert abs(float(arm_obj["ler_ci95_low"]) - cp["ci95_low"]) < 1e-7
