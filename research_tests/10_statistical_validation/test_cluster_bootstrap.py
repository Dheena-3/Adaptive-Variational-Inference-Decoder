"""Statistical Validation: Genuine BCa vs Percentile Trajectory Cluster Bootstrap (`10_statistical_validation`)."""

from __future__ import annotations

import json
import numpy as np
import pytest

from common.cluster_bootstrap import (
    paired_bca_bootstrap_ci,
    paired_percentile_bootstrap_ci,
)
from common.paths import RESEARCH_ROOT


@pytest.mark.contract
def test_bca_and_percentile_bootstrap_behavior_and_zero_variance() -> None:
    # Skewed trajectory differences: BCa skew adjustment shifts bounds compared to raw percentile
    skewed = np.array([-0.08, -0.04, -0.03, -0.02, -0.02, -0.01, -0.01, -0.005, -0.004, -0.002])
    bca = paired_bca_bootstrap_ci(skewed, confidence=0.95, n_resamples=10000, seed=2026)
    pct = paired_percentile_bootstrap_ci(skewed, confidence=0.95, n_resamples=10000, seed=2026)

    assert bca["method"] == "paired_trajectory_bca_bootstrap"
    assert pct["method"] == "paired_trajectory_percentile_bootstrap"
    assert bca["independent_units"] == 10
    assert bca["n_resamples"] == 10000 and bca["seed"] == 2026
    assert abs(bca["acceleration_a"]) > 1e-4, "BCa acceleration must be non-zero on skewed trajectories"
    assert bca["confidence_interval"] != pct["confidence_interval"]
    assert bca["confidence_interval"][0] < bca["estimate"] < bca["confidence_interval"][1]

    # All-zero degenerate differences must handle cleanly without NaNs
    zeros = np.zeros(8, dtype=np.float64)
    zb = paired_bca_bootstrap_ci(zeros, confidence=0.95, n_resamples=10000, seed=2026)
    assert zb["degenerate_zero_variance"] is True
    assert zb["confidence_interval"] == [0.0, 0.0]


@pytest.mark.scientific
@pytest.mark.publication
def test_processed_confidence_intervals_use_10000_bca_resamples() -> None:
    ci_p = RESEARCH_ROOT / "results" / "processed" / "confidence_intervals.json"
    assert ci_p.is_file(), f"Missing {ci_p}"
    data = json.loads(ci_p.read_text(encoding="utf-8"))
    for ent in data["intervals"]:
        assert ent["bootstrap_resamples"] == 10000
        assert ent["bootstrap_seed"] == 2026
        assert len(ent["bca_95_ci"]) == 2 and ent["bca_95_ci"][0] <= ent["bca_95_ci"][1]
        assert len(ent["percentile_95_ci"]) == 2
        assert ent["pooled_descriptive_binomial"]["control"]["descriptive_only"] is True
