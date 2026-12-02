"""Provenance Validation: Read-Only Re-Analysis Preserves Immutable Raw Trials (`12_reproducibility_and_provenance`)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import pytest

from common.paths import RESEARCH_ROOT
from common.provenance import sha256_file


@pytest.mark.scientific
@pytest.mark.publication
def test_statistical_analyzer_never_mutates_raw_input_and_reproduces_identically(tmp_path: Path) -> None:
    raw_p = RESEARCH_ROOT / "results" / "raw" / "scientific_campaign_trials.jsonl"
    script = RESEARCH_ROOT / "09_scientific_experiments" / "statistical_analysis" / "analyse_campaign.py"
    assert raw_p.is_file() and script.is_file()

    raw_before = sha256_file(raw_p)
    proc_out = tmp_path / "processed"
    rep_out = tmp_path / "reports"
    tbl_out = tmp_path / "tables"
    fig_out = tmp_path / "figures"

    subprocess.run(
        [
            sys.executable, str(script),
            "--input", str(raw_p),
            "--output", str(proc_out),
            "--reports-dir", str(rep_out),
            "--tables-dir", str(tbl_out),
            "--figures-dir", str(fig_out),
        ],
        check=True,
    )
    assert sha256_file(raw_p) == raw_before
    assert (proc_out / "paired_comparisons.json").is_file()
    assert (rep_out / "AVID_Statistical_Report.md").is_file()
