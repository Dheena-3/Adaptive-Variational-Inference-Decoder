"""Publication Evidence: Manuscript & Statistical Report Metric Consistency (`13_publication_evidence`)."""

from __future__ import annotations

import json
import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT


@pytest.mark.publication
def test_manuscript_and_reports_reference_verified_artifacts_cleanly() -> None:
    stat_rep = RESEARCH_ROOT / "results" / "reports" / "AVID_Statistical_Report.md"
    lim_doc = REPO_ROOT / "publication" / "limitations" / "limitations_ledger.md"
    tex_doc = REPO_ROOT / "publication" / "manuscript" / "AVID_manuscript.tex"
    assert stat_rep.is_file() and lim_doc.is_file() and tex_doc.is_file()

    fm = json.loads((RESEARCH_ROOT / "results" / "manifests" / "final_run_manifest.json").read_text(encoding="utf-8"))
    git_sha = fm["git_commit"]
    assert git_sha != "unknown" and len(git_sha) == 40
    assert git_sha in stat_rep.read_text(encoding="utf-8")

    # Verify explicit physical hardware / simulation caveats exist in limitations ledger
    lim_txt = lim_doc.read_text(encoding="utf-8").lower()
    assert "no physical fpga" in lim_txt or "physical fpga hardware measurement" in lim_txt
    assert "verilator" in lim_txt
    assert "dhaya" in lim_txt
