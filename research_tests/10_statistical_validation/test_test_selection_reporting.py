"""Statistical Validation: Hypothesis Test Reporting Without Silent t-Test Substitution (`10_statistical_validation`)."""

from __future__ import annotations

import json
import numpy as np
import pytest

from common.paths import RESEARCH_ROOT
from common.stats_utils import paired_wilcoxon


@pytest.mark.contract
def test_wilcoxon_handles_all_zero_and_small_samples_explicitly() -> None:
    w_zero = paired_wilcoxon(np.zeros(12))
    assert w_zero["hypothesis_test"] == "wilcoxon_signed_rank"
    assert w_zero["status"] == "all_zero_differences"
    assert w_zero["valid_test"] is False
    assert w_zero["fallback_used"] is False
    assert w_zero["p_value"] == 1.0

    # Small non-zero count uses exact Wilcoxon, never silently swapping to Student-t
    w_small = paired_wilcoxon(np.array([-0.02, -0.03, -0.01, -0.04]))
    assert "wilcoxon" in w_small["hypothesis_test"]
    assert w_small["status"] == "small_nonzero_sample_exact"
    assert w_small["tie_aware_exact"] is True
    assert abs(w_small["p_value"] - 0.125) < 1e-12

    # Tied non-zero absolute differences in small samples use tie-aware exact permutation
    w_tied = paired_wilcoxon(np.array([-0.02, -0.02, -0.02, -0.02, -0.04, -0.04]))
    assert w_tied["hypothesis_test"] == "wilcoxon_signed_rank_exact"
    assert w_tied["status"] == "exact_tie_aware_permutation"
    assert w_tied["has_ties"] is True
    assert w_tied["tie_aware_exact"] is True
    assert abs(w_tied["p_value"] - (2.0 / 64.0)) < 1e-12


@pytest.mark.scientific
@pytest.mark.publication
def test_processed_comparisons_report_exact_wilcoxon_method() -> None:
    p = RESEARCH_ROOT / "results" / "processed" / "paired_comparisons.json"
    assert p.is_file()
    comps = json.loads(p.read_text(encoding="utf-8"))["comparisons"]
    assert len(comps) >= 10
    for c in comps:
        assert "wilcoxon" in c["hypothesis_test"]
        assert "hypothesis_test_status" in c
        assert c["independent_units"] == c["matched_units"] >= 2
