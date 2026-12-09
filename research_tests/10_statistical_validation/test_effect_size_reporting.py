"""Statistical Validation: Absolute & Relative Effect-Size Reporting (`10_statistical_validation`)."""

from __future__ import annotations

import json
import pytest

from common.paths import RESEARCH_ROOT
from common.stats_utils import calculate_effect_size


@pytest.mark.contract
def test_effect_size_reports_both_absolute_and_relative_metrics() -> None:
    ctrl = [0.10, 0.12, 0.08, 0.10]
    treat = [0.05, 0.06, 0.04, 0.05]
    eff = calculate_effect_size(ctrl, treat)
    assert abs(eff["absolute_ler_difference"] - (-0.05)) < 1e-12
    assert abs(eff["absolute_ler_reduction"] - 0.05) < 1e-12
    assert abs(eff["relative_ler_reduction_pct"] - 50.0) < 1e-9
    assert eff["cohen_dz"] > 0.0


@pytest.mark.scientific
@pytest.mark.publication
def test_processed_comparisons_include_absolute_and_relative_effect_sizes() -> None:
    p = RESEARCH_ROOT / "results" / "processed" / "paired_comparisons.json"
    assert p.is_file()
    comps = json.loads(p.read_text(encoding="utf-8"))["comparisons"]
    for c in comps:
        assert "absolute_ler_difference" in c and "relative_ler_reduction" in c and "cohen_dz" in c
        assert abs((c["treatment_ler"] - c["control_ler"]) - c["absolute_ler_difference"]) < 1e-9
