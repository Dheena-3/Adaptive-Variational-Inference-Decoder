"""Nested tests validating WP3 complexity and identifiability deliverables under dataset/wp3_complexity/."""

from __future__ import annotations

import json
from pathlib import Path

WP3_DIR = Path(__file__).resolve().parent.parent
DATASET_ROOT = WP3_DIR.parent


def test_wp3_artifacts_and_protocol_docs_exist() -> None:
    assert (WP3_DIR / "results" / "wp3_complexity_summary.json").is_file()
    assert (WP3_DIR / "results" / "wp3_evidence_matrix.csv").is_file()
    assert (WP3_DIR / "logs" / "wp3_complexity.log").is_file()
    assert (DATASET_ROOT / "DATASET_MANIFEST.json").is_file()
    assert (DATASET_ROOT / "reports" / "AVID_DQ_Protocol_and_References.md").is_file()
    assert (DATASET_ROOT / "reports" / "AVID_DQ_Statistical_Evidence_Report.md").is_file()
    for fig_name in ("fig_wp3_variance_and_cv_strategies.png", "fig_wp3_profile_likelihood_and_dof.png"):
        fig = WP3_DIR / "plots" / fig_name
        assert fig.is_file() and fig.stat().st_size > 10000


def test_wp3_identifiability_ess_and_evidence_matrix() -> None:
    summary = json.loads((WP3_DIR / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))
    vd = summary["variance_decomposition"]
    assert 0.0 <= vd["var02_03_epoch_ler_hierarchical"]["icc"] <= 1.0
    assert 0.0 <= vd["var02_03_binary_logical_hierarchical"]["icc"] <= 1.0

    pi = summary["parameter_identifiability"]
    assert pi["par03_jacobian_rank_32state_calibrated"] > pi["par03_jacobian_rank_16state"]
    assert len(pi["par07_raue_profile_likelihood"]) >= 4

    dof = summary["dof_and_sample_sufficiency"]
    assert dof["dof02_entropy_effective_rank_obs82"] <= dof["dof01_algebraic_rank_obs82"]
    assert dof["ess_kish_design_effect"]["epoch_level"]["kish_ess"] <= 768.0
    assert "not interchangeable" in dof["ess_distinction_note"].lower()
    assert "leave_one_scenario_out_rmse" in dof["cv_strategies_separated"]

    matrix = summary["model_selection_evidence_matrix"]
    assert len(matrix) >= 5

    # Verify protocol contains all 26 academic citations [R1]..[R26]
    proto_txt = (DATASET_ROOT / "reports" / "AVID_DQ_Protocol_and_References.md").read_text(encoding="utf-8")
    for idx in range(1, 27):
        assert f"[R{idx}]" in proto_txt
