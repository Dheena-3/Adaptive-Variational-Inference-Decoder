"""Nested tests validating the main collected AVID-DQ dataset under dataset/main/."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.provenance import sha256_file
from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test, validate_main_dataset


def test_main_dataset_sha256_integrity_and_dimensions() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    main_dir = ctx["main_dir"]
    manifest = json.loads((main_dir / "dataset_sha256.json").read_text(encoding="utf-8"))

    assert manifest["source_layer"] == "layer1_canonical_stimulus_only"
    assert manifest["use_rtl_daemon"] is False
    assert manifest["trajectories"] == ctx["expected_trajectories"]
    assert manifest["rounds_per_trajectory"] == ctx["expected_rounds"]
    assert manifest["total_shots"] == manifest["trajectories"] * manifest["rounds_per_trajectory"]
    assert manifest["total_calibration_labelled"] > 0
    assert manifest["total_ambiguous_syndrome_z"] > 0

    for fname, meta in manifest["files"].items():
        p = main_dir / fname
        assert p.is_file(), f"Missing dataset artifact: {p}"
        assert p.stat().st_size == meta["bytes"]
        assert sha256_file(p) == meta["sha256"], f"SHA-256 mismatch on {fname}"

    gate = validate_main_dataset(main_dir=main_dir, raw_dir=ctx["raw_root"] / "raw")
    assert gate["status"] == "PASS"


def test_main_dataset_raw_shards_and_reconciliation() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    raw_root = ctx["raw_root"]
    assert (raw_root / "manifests" / "avid_dq_v1_manifest.json").is_file()
    assert (raw_root / "manifests" / "split_manifest.json").is_file()
    assert (raw_root / "metadata" / "collection_log.json").is_file()

    # Legacy seven_stage_v1 reconciliation manifest remains distinct and untouched
    rec = json.loads((REPO_ROOT / "datasets" / "seven_stage_v1" / "manifests" / "reconciliation_manifest.json").read_text(encoding="utf-8"))
    assert rec["trajectories_count"] == 13
    assert rec["independent_from"] == "avid_dq_v1"
    assert "never be pooled" in rec["reconciliation_policy"].lower()

    traj_rows = list(csv.DictReader((ctx["main_dir"] / "avid_dq_trajectories.csv").open(encoding="utf-8")))
    assert len(traj_rows) == ctx["expected_trajectories"]
    assert all(r["source_layer"] == "layer1_canonical_stimulus_only" for r in traj_rows)
