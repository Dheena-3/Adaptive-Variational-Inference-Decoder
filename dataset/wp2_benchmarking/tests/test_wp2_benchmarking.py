"""Nested tests validating WP2 dataset benchmarking deliverables under dataset/wp2_benchmarking/."""

from __future__ import annotations

import json
from pathlib import Path

WP2_DIR = Path(__file__).resolve().parent.parent


def test_wp2_artifacts_and_logs_exist() -> None:
    assert (WP2_DIR / "results" / "wp2_benchmarking_summary.json").is_file()
    assert (WP2_DIR / "results" / "wp2_distributional_similarity.csv").is_file()
    assert (WP2_DIR / "logs" / "wp2_benchmarking.log").is_file()
    for fig_name in ("fig_wp2_ambiguity_and_bayes_floor.png", "fig_wp2_distribution_similarity.png"):
        fig = WP2_DIR / "plots" / fig_name
        assert fig.is_file() and fig.stat().st_size > 10000


def test_wp2_integrity_ambiguity_and_similarity_gates() -> None:
    summary = json.loads((WP2_DIR / "results" / "wp2_benchmarking_summary.json").read_text(encoding="utf-8"))
    dq = summary["integrity_dq01_to_dq10"]
    assert dq["DQ-01_schema_complete"] is True
    assert dq["DQ-03_unique_record_ids"] is True
    assert dq["DQ-04_syndrome_ordering_100pct"] is True
    assert dq["DQ-06_correction_equivalence_100pct"] is True
    assert dq["DQ-07_zero_ground_truth_leakage"] is True
    assert dq["DQ-08_seed_reproducibility"] is True
    assert dq["DQ-10_partition_trajectory_disjoint"] is True

    sb = summary["scenario_benchmark"]
    for sc in ("stationary", "correlated", "burst", "drifting"):
        assert sc in sb
        assert 0.0 < sb[sc]["lab04_conditional_entropy_emp_bits"] <= sb[sc]["lab03_logical_entropy_bits"]
        assert sb[sc]["lab08_bayes_floor_ler"] <= sb[sc]["empirical_static_ler_mean"] + 0.01

    rows = summary["distribution_similarity_db01_to_db08"]
    assert len(rows) == 8
    heldout_rows = [r for r in rows if r["scenario"] == "correlated" and r["split_b"] == "test"]
    assert len(heldout_rows) == 1 and heldout_rows[0]["interpretation"] == "intentional_heldout_generalization"
