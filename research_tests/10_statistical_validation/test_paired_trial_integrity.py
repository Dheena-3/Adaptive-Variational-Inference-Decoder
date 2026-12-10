"""Statistical Validation: Paired Trial Matching & Integrity (`10_statistical_validation`)."""

from __future__ import annotations

import json
import pytest

from common.paired_trials import align_paired_trial_records
from common.paths import RESEARCH_ROOT


@pytest.mark.contract
def test_paired_matcher_rejects_missing_duplicate_and_mismatched_stimuli() -> None:
    base_c = {
        "experiment_id": "E_TEST",
        "trajectory_id": "T1",
        "trial_id": "T1_c",
        "arm": "C0",
        "stimulus_record_count": 256,
        "stimulus_sha256": "a" * 64,
        "consumed_event_ids_sha256": "b" * 64,
        "first_event_id": 0,
        "last_event_id": 255,
        "checkpoint_sha256": "c" * 64,
        "configuration_sha256": "d" * 64,
        "ler": 0.1,
    }
    base_t = {**base_c, "trial_id": "T1_t", "arm": "C2", "ler": 0.05}
    aligned_c, aligned_t, rep = align_paired_trial_records(
        [base_c, base_t], experiment_id="E_TEST", control_arm="C0", treatment_arm="C2"
    )
    assert len(aligned_c) == len(aligned_t) == 1
    assert rep["stimulus_match_verified"] is True

    # Missing trajectory in treatment
    extra_c = {**base_c, "trajectory_id": "T2", "trial_id": "T2_c"}
    with pytest.raises(ValueError, match="Unmatched trajectories"):
        align_paired_trial_records([base_c, extra_c, base_t], experiment_id="E_TEST", control_arm="C0", treatment_arm="C2")

    # Duplicate trajectory in control
    with pytest.raises(ValueError, match="Duplicate trajectory"):
        align_paired_trial_records([base_c, base_c, base_t], experiment_id="E_TEST", control_arm="C0", treatment_arm="C2")

    # Mismatched stimulus hash even with identical trajectory_id
    bad_hash_t = {**base_t, "stimulus_sha256": "f" * 64}
    with pytest.raises(ValueError, match="stimulus_sha256"):
        align_paired_trial_records([base_c, bad_hash_t], experiment_id="E_TEST", control_arm="C0", treatment_arm="C2")

    # Mismatched event count
    bad_cnt_t = {**base_t, "stimulus_record_count": 250}
    with pytest.raises(ValueError, match="stimulus_record_count"):
        align_paired_trial_records([base_c, bad_cnt_t], experiment_id="E_TEST", control_arm="C0", treatment_arm="C2")


@pytest.mark.scientific
@pytest.mark.publication
def test_archived_stimulus_matching_report_verified() -> None:
    rep_p = RESEARCH_ROOT / "results" / "processed" / "stimulus_matching_report.json"
    assert rep_p.is_file(), f"Missing {rep_p}; run analyse_campaign.py"
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["all_matched"] is True
    assert len(rep["pairs"]) >= 10
    for p in rep["pairs"]:
        assert p["stimulus_match_verified"] is True
        assert p["independent_units"] == p["matched_units"] >= 2
