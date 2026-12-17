"""Integration test validating cross-WP dependency contracts (WP1 -> WP2 -> WP3)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test, validate_cross_wp_consistency


def test_cross_wp_dependency_contract_passes() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    wp1 = json.loads((ctx["wp1_dir"] / "results" / "wp1_covariance_summary.json").read_text(encoding="utf-8"))
    wp2 = json.loads((ctx["wp2_dir"] / "results" / "wp2_benchmarking_summary.json").read_text(encoding="utf-8"))
    wp3 = json.loads((ctx["wp3_dir"] / "results" / "wp3_complexity_summary.json").read_text(encoding="utf-8"))

    gate = validate_cross_wp_consistency(wp1=wp1, wp2=wp2, wp3=wp3)
    assert gate["status"] == "PASS"
    assert wp3["parameter_identifiability"]["par08_09_recovery_bias_and_rmse"] == wp1["parameter_covariance"]["mean_rmse_21"]
