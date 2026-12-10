"""Provenance Validation: Consumed-Stimulus Hash Parity Across Arms (`12_reproducibility_and_provenance`)."""

from __future__ import annotations

import json
import pytest

from common.paired_trials import align_paired_trial_records
from common.paths import RESEARCH_ROOT


@pytest.mark.scientific
@pytest.mark.publication
def test_raw_jsonl_trials_satisfy_exact_stimulus_and_event_id_matching() -> None:
    raw_p = RESEARCH_ROOT / "results" / "raw" / "scientific_campaign_trials.jsonl"
    assert raw_p.is_file(), f"Missing {raw_p}"
    rows = [json.loads(ln) for ln in raw_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) > 0

    for eid in ("EXP-01", "EXP-02", "EXP-03_corr_12", "EXP-04", "EXP-05_shots_256", "EXP-06", "EXP-08", "EXP-09", "EXP-11"):
        c0, c2, rep = align_paired_trial_records(
            rows, experiment_id=eid, control_arm="C0_static", treatment_arm="C2_calibrated_v2",
            check_identical_checkpoint=False, check_identical_config=False,
        )
        assert rep["stimulus_match_verified"] is True
        assert len(c0) == len(c2) >= 8
