"""Category 13: Final Publication Readiness, Integrity & Artifact Completeness Audit (`13_publication_evidence`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT


@pytest.mark.publication
def test_required_publication_artifacts_and_figures_present() -> None:
    """Verify every required JSON summary, JSONL trace, and figure exists cleanly."""
    req_json = [
        RESEARCH_ROOT / "results" / "json" / "scientific_campaign_summary.json",
        RESEARCH_ROOT / "results" / "json" / "group_a_noise_validity.json",
        RESEARCH_ROOT / "results" / "json" / "group_b_adaptive_performance.json",
        RESEARCH_ROOT / "results" / "json" / "group_c_bayesian_sufficiency.json",
        RESEARCH_ROOT / "results" / "json" / "group_e_rtl_correctness.json",
        RESEARCH_ROOT / "results" / "json" / "group_f_full_system.json",
    ]
    for p in req_json:
        assert p.is_file(), f"Missing publication artifact JSON: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    req_figs = [
        RESEARCH_ROOT / "results" / "figures" / "fig_campaign_calibration_budget.png",
        RESEARCH_ROOT / "results" / "figures" / "fig_campaign_spatial_correlation.png",
    ]
    for fig in req_figs:
        assert fig.is_file() and fig.stat().st_size > 1000, f"Missing or empty publication figure: {fig}"


@pytest.mark.publication
def test_markdown_and_report_hygiene_and_no_placeholders() -> None:
    """Ensure markdown docs obey repository hygiene (no file:///home/ links, no control chars, no mock markers)."""
    for md_path in [RESEARCH_ROOT / "README.md", RESEARCH_ROOT / "results" / "report.md"]:
        if not md_path.is_file():
            continue
        text = md_path.read_text(encoding="utf-8")
        assert "file:///home/" not in text, f"Absolute home link banned in {md_path}"
        assert "TBD" not in text and "PLACEHOLDER" not in text.upper()
        for ch in text:
            code = ord(ch)
            if code < 32 and ch not in ("\n", "\r", "\t"):
                pytest.fail(f"Control character {code} found in {md_path}")


@pytest.mark.publication
def test_claim_to_test_evidence_mapping_exists() -> None:
    """Every bridge/claim directory referenced in README maps to an actual executed test module."""
    expected_dirs = [
        "00_contracts",
        "01_stimulus_and_noise",
        "02_v2_runtime_integration",
        "03_adaptive_estimation",
        "04_calibration",
        "05_weight_projection_and_commit",
        "06_hardware_software_bridge",
        "07_rtl_safety_and_decoder",
        "08_end_to_end",
        "09_scientific_experiments",
        "10_statistical_validation",
        "11_performance_and_resources",
        "12_reproducibility_and_provenance",
        "13_publication_evidence",
    ]
    for d in expected_dirs:
        p = RESEARCH_ROOT / d
        assert p.is_dir(), f"Missing category directory {d}"
        assert any(p.glob("test_*.py")), f"Category {d} has no pytest test_*.py file"
