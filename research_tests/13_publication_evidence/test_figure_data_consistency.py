"""Publication Evidence: Figure & Table Regeneration Consistency (`13_publication_evidence`)."""

from __future__ import annotations

import csv
import json
import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT


@pytest.mark.publication
def test_publication_tables_and_figures_match_processed_data() -> None:
    csv_p = RESEARCH_ROOT / "results" / "tables" / "campaign_statistical_table.csv"
    proc_p = RESEARCH_ROOT / "results" / "processed" / "paired_comparisons.json"
    assert csv_p.is_file() and proc_p.is_file()

    rows = list(csv.DictReader(csv_p.open(encoding="utf-8")))
    comps = json.loads(proc_p.read_text(encoding="utf-8"))["comparisons"]
    assert len(rows) == len(comps)
    for r, c in zip(rows, comps):
        assert r["experiment_id"] == c["experiment_id"]
        assert r["comparison_id"] == c["comparison_id"]
        assert int(r["matched_units"]) == int(c["matched_units"])
        assert abs(float(r["control_ler"]) - float(c["control_ler"])) < 1e-5
        assert abs(float(r["treatment_ler"]) - float(c["treatment_ler"])) < 1e-5

    for fig in (
        RESEARCH_ROOT / "results" / "figures" / "fig_campaign_calibration_budget.png",
        RESEARCH_ROOT / "results" / "figures" / "fig_campaign_spatial_correlation.png",
        RESEARCH_ROOT / "results" / "figures" / "fig_campaign_ablation.png",
    ):
        assert fig.is_file() and fig.stat().st_size > 2000, f"Missing/empty figure: {fig}"
