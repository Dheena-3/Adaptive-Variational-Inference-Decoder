"""Category 15 Research Readiness: Publication Figures Regenerate Cleanly (`15_research_readiness`)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import pytest

from common.paths import RESEARCH_ROOT


@pytest.mark.scientific
@pytest.mark.publication
def test_figures_and_tables_regenerate_into_isolated_dir(tmp_path: Path) -> None:
    raw_p = RESEARCH_ROOT / "results" / "raw" / "scientific_campaign_trials.jsonl"
    script = RESEARCH_ROOT / "09_scientific_experiments" / "statistical_analysis" / "analyse_campaign.py"
    figs = tmp_path / "figs"
    tbls = tmp_path / "tbls"
    subprocess.run(
        [
            sys.executable, str(script),
            "--input", str(raw_p),
            "--output", str(tmp_path / "proc"),
            "--reports-dir", str(tmp_path / "rep"),
            "--tables-dir", str(tbls),
            "--figures-dir", str(figs),
        ],
        check=True,
    )
    assert (figs / "fig_campaign_calibration_budget.png").is_file()
    assert (figs / "fig_campaign_ablation.png").is_file()
    assert (tbls / "campaign_statistical_table.csv").is_file()
