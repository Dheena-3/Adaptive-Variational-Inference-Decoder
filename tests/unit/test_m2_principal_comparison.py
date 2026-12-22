"""Unit tests for the frozen M2 principal matched decoder comparison runner."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_m2_principal_comparison as m2cmp  # noqa: E402


def test_paired_bootstrap_ci_deterministic_and_exact() -> None:
    a = [0.10, 0.12, 0.11, 0.09]
    b = [0.05, 0.07, 0.06, 0.04]
    mean1, lo1, hi1 = m2cmp.paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    mean2, lo2, hi2 = m2cmp.paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    assert np.isclose(mean1, 5.0)
    assert np.isclose(lo1, 5.0)
    assert np.isclose(hi1, 5.0)
    assert (mean1, lo1, hi1) == (mean2, lo2, hi2)


def test_cli_dry_run_reports_modes_and_bridge() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_m2_principal_comparison.py"), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["dry_run"] is True
    assert payload["modes"] == ["static", "joint_dp_proj", "avid_r2d2"]
    assert payload["jobs"] == 4 * 3 * 10
    assert payload["bridge_mode"] in ("cpp_cycle_exact_reference_fallback", "native_verilator_rtl")


def test_archived_m2_handover_outputs_match_manifest() -> None:
    out_dir = REPO_ROOT / "release" / "AVID_UNIFIED_RC_2026-12-18" / "HANDOVER_WEEK3" / "principal_comparison"
    manifest_p = out_dir / "sha256_manifest.json"
    assert manifest_p.is_file(), f"Missing archived manifest: {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["record_count"] > 0
    for name, meta in manifest["outputs"].items():
        p = out_dir / name
        assert p.is_file(), f"Missing archived output: {p}"
        assert m2cmp.sha256_file(p) == meta["sha256"], f"SHA-256 mismatch on {name}"
