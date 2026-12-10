"""Statistical Validation: Inferential Trajectory vs Descriptive Pooled CIs (`10_statistical_validation`)."""

from __future__ import annotations

import pytest

from common.confidence_intervals import (
    inferential_difference_ci,
    paired_mean_ci,
    pooled_binomial_descriptive_ci,
)


@pytest.mark.contract
def test_confidence_interval_separation_between_trajectory_and_pooled_shot() -> None:
    diffs = [-0.04, -0.05, -0.06, -0.03, -0.045, -0.055, -0.035, -0.05]
    t_ci = paired_mean_ci(diffs, confidence=0.95)
    assert t_ci["method"] == "paired_trajectory_student_t"
    assert t_ci["independent_units"] == len(diffs)
    assert t_ci["confidence_interval"][0] < t_ci["estimate"] < t_ci["confidence_interval"][1]

    bca_ci = inferential_difference_ci(diffs, method="bca", n_resamples=10000, seed=2026)
    assert bca_ci["method"] == "paired_trajectory_bca_bootstrap"

    pool = pooled_binomial_descriptive_ci(50, 2000, confidence=0.95)
    assert pool["descriptive_only"] is True
    assert pool["assumption"] == "independent_binomial_shots"
    assert pool["ci95_low"] < pool["rate"] < pool["ci95_high"]
