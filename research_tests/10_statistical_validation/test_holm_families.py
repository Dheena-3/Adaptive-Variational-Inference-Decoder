"""Statistical Validation: Explicit Hypothesis Family & Holm-Bonferroni Control (`10_statistical_validation`)."""

from __future__ import annotations

import json
import pytest

from common.multiple_testing import holm_bonferroni, load_hypothesis_families
from common.paths import RESEARCH_ROOT


@pytest.mark.contract
def test_holm_family_enforces_declared_hypotheses_and_separates_exploratory() -> None:
    cfg = load_hypothesis_families()
    assert "primary_adaptation" in cfg["families"]
    assert "calibration_budget" in cfg["families"]

    with pytest.raises(ValueError, match="Undeclared hypothesis family"):
        holm_bonferroni([0.01, 0.02], family_name="fabricated_family", require_declared_family=True)

    # Missing/extra hypothesis inside frozen confirmatory family must fail
    with pytest.raises(ValueError, match="mismatch"):
        holm_bonferroni({"EXP-02_C2_vs_C0": 0.01}, family_name="primary_adaptation", is_exploratory=False)

    # Valid adjustment across declared primary family
    p_map = {h: 0.001 * (i + 1) for i, h in enumerate(cfg["families"]["primary_adaptation"]["hypotheses"])}
    res = holm_bonferroni(p_map, family_name="primary_adaptation", is_exploratory=False)
    assert res["m_hypotheses"] == len(p_map)
    assert all(res["adjusted_p_values"][h] >= res["raw_p_values"][h] for h in p_map)


@pytest.mark.scientific
@pytest.mark.publication
def test_processed_hypothesis_families_archived_cleanly() -> None:
    hp = RESEARCH_ROOT / "results" / "processed" / "hypothesis_tests.json"
    assert hp.is_file(), f"Missing {hp}"
    data = json.loads(hp.read_text(encoding="utf-8"))
    fams = data["families"]
    assert "primary_adaptation" in fams and fams["primary_adaptation"]["is_exploratory"] is False
    assert "calibration_budget" in fams and fams["calibration_budget"]["is_exploratory"] is False
    if "secondary_comparisons" in fams:
        assert fams["secondary_comparisons"]["is_exploratory"] is True
