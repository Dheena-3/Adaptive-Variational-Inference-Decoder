"""Category 15 Research Readiness: Archived Package Completeness & Cleanliness (`15_research_readiness`)."""

from __future__ import annotations

import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT


@pytest.mark.publication
def test_research_readiness_package_artifacts_complete() -> None:
    required = [
        REPO_ROOT / "run_end_to_end.sh",
        REPO_ROOT / "run_publication_gate.sh",
        REPO_ROOT / "run_scientific_campaign.py",
        RESEARCH_ROOT / "configs" / "experiment_matrix.yaml",
        RESEARCH_ROOT / "configs" / "hypothesis_families.yaml",
        RESEARCH_ROOT / "configs" / "statistical_policy.yaml",
        RESEARCH_ROOT / "results" / "reports" / "AVID_Statistical_Report.md",
        RESEARCH_ROOT / "results" / "manifests" / "final_run_manifest.json",
        REPO_ROOT / "publication" / "manuscript" / "AVID_manuscript.tex",
        REPO_ROOT / "publication" / "methods" / "architecture.md",
        REPO_ROOT / "publication" / "methods" / "experimental_protocol.md",
        REPO_ROOT / "publication" / "methods" / "statistical_methods.md",
        REPO_ROOT / "publication" / "limitations" / "limitations_ledger.md",
        REPO_ROOT / "publication" / "evidence" / "claim_to_evidence.yaml",
        REPO_ROOT / "publication" / "evidence" / "implementation_evidence.md",
        REPO_ROOT / "publication" / "evidence" / "experiment_evidence.md",
        REPO_ROOT / "publication" / "evidence" / "reproduction_instructions.md",
    ]
    for p in required:
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty readiness deliverable: {p}"
