"""Unit tests verifying the archived Week 3 matched single/pair calibration-to-correction trace."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_DIR = (
    REPO_ROOT
    / "release"
    / "AVID_UNIFIED_RC_2026-12-18"
    / "HANDOVER_WEEK3"
    / "calibration_trace"
)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_trace_manifest_and_schema() -> None:
    man = json.loads((TRACE_DIR / "sha256_manifest.json").read_text(encoding="utf-8"))
    for fname, meta in man["files"].items():
        p = TRACE_DIR / fname
        assert p.is_file(), f"Missing trace artifact: {p}"
        assert _sha256(p) == meta["sha256"], f"Hash mismatch: {fname}"

    data = json.loads((TRACE_DIR / "calibration_to_correction_trace.json").read_text(encoding="utf-8"))
    traces = data["traces"]
    assert len(traces) == 10  # 2 scenarios x (4 avid_r2d2 rules + 1 joint_dp_proj hybrid_ab)

    for tr in traces:
        lc = tr["labeled_counts"]
        se = tr["settled_epoch"]
        ru = se["rtl_weight_update"]
        fc = tr["final_correction_g4"]
        assert "runtime_record_path" in lc and "avid_daemon.cpp" in lc["runtime_record_path"]
        assert len(se["theta_z_21d"]) == 21
        assert len(se["base_q78_z"]) == 9
        assert len(se["final_q78_z"]) == 9
        assert ru["commit_acked"] is True
        assert ru["checksum_after"].startswith("0x")
        assert fc["syndrome_hex"] == "0x04"

    # Verify matched single veto active under veto & hybrid_ab, and not active under hybrid_a
    single_by_rule = {
        t["rule_tag"]: t for t in traces
        if t["scenario"] == "alias_single_hot_matched" and t["controller_mode"] == "avid_r2d2"
    }
    assert single_by_rule["veto"]["labeled_counts"]["g4_veto_active_in_rule"] is True
    assert single_by_rule["hybrid_ab"]["labeled_counts"]["g4_veto_active_in_rule"] is True
    assert single_by_rule["hybrid_a"]["labeled_counts"]["g4_veto_active_in_rule"] is False
    assert single_by_rule["hybrid_ab"]["final_correction_g4"]["chosen_fault"] == "Z3"

    # Verify correlated hot pair is NOT vetoed on g=4 and picks pair Z4Z5
    pair_hab = next(
        t for t in traces
        if t["scenario"] == "correlated_noise" and t["controller_mode"] == "avid_r2d2" and t["rule_tag"] == "hybrid_ab"
    )
    assert pair_hab["labeled_counts"]["g4_veto_bit_set"] is False
    assert pair_hab["final_correction_g4"]["chosen_fault"] == "Z4Z5"
    assert pair_hab["trajectory_outcome"]["delta_pp"] < 0.0
