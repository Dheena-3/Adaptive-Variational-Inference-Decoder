"""Unit tests verifying Week 3 calibration claim reconciliation & Task 17 provenance audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOVER_DIR = REPO_ROOT / "release" / "AVID_UNIFIED_RC_2026-12-18" / "HANDOVER_WEEK3"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_reconciliation_manifest_and_claims() -> None:
    man = json.loads((HANDOVER_DIR / "reconciliation_sha256_manifest.json").read_text(encoding="utf-8"))
    for fname, meta in man["files"].items():
        p = HANDOVER_DIR / fname
        assert p.is_file(), f"Missing reconciliation artifact: {p}"
        assert _sha256(p) == meta["sha256"], f"Hash mismatch: {fname}"

    data = json.loads((HANDOVER_DIR / "calibration_claims_reconciliation.json").read_text(encoding="utf-8"))
    assert len(data["claim_matrix"]) >= 6
    assert len(data["calibrated_vs_uncalibrated_r2d2"]) == 16  # 4 scenarios x 4 avid_r2d2 configs

    # Verify Task 17 absence is explicitly documented as UNVERIFIED rather than fabricated
    t17 = next(c for c in data["claim_matrix"] if "Task 17" in c["claim"])
    assert "UNVERIFIED" in t17["status"]

    # Verify hybrid_ab beats uncalibrated avid_r2d2 on both single-hot scenarios
    by_pair = {(r["scenario"], r["mode_key"]): r for r in data["calibrated_vs_uncalibrated_r2d2"]}
    for sc in ("alias_single_hot_matched", "heldout_alias_single_08"):
        assert by_pair[(sc, "avid_r2d2+hybrid_ab256")]["cal_minus_uncal_pp"] < -4.0
        assert by_pair[(sc, "avid_r2d2+hybrid_ab256")]["mean_ler_pct"] < by_pair[(sc, "avid_r2d2+veto256")]["mean_ler_pct"]

    # Verify correlated/heldout pair scenarios stay strongly below static under hybrid_ab
    for sc in ("correlated_noise", "heldout_multi_pair_12_67"):
        assert by_pair[(sc, "avid_r2d2+hybrid_ab256")]["vs_static_pp"] < -3.0
