"""Nested tests validating the main collected dataset under dataset/main/."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

MAIN_DIR = Path(__file__).resolve().parent.parent
FORBIDDEN_INFERENCE_FIELDS = {
    "err_z_mask",
    "err_x_mask",
    "readout_flip_x",
    "readout_flip_z",
    "logical_z",
    "logical_x",
    "joint_logical_class",
    "ref_corr_z",
    "ref_corr_x",
    "true_theta_z_21",
    "true_theta_x_21",
    "true_theta",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_main_dataset_sha256_integrity_and_dimensions() -> None:
    sha_file = MAIN_DIR / "dataset_sha256.json"
    assert sha_file.is_file(), f"Missing {sha_file}"
    manifest = json.loads(sha_file.read_text(encoding="utf-8"))
    assert manifest["trajectories"] == 48
    assert manifest["rounds_per_trajectory"] >= 4096
    assert manifest["total_shots"] == manifest["trajectories"] * manifest["rounds_per_trajectory"]
    assert manifest["total_calibration_labelled"] > 0
    assert manifest["total_ambiguous_syndrome_z"] > 0

    for fname, meta in manifest["files"].items():
        p = MAIN_DIR / fname
        assert p.is_file(), f"Missing dataset artifact: {p}"
        assert p.stat().st_size == meta["bytes"]
        assert _sha256(p) == meta["sha256"], f"SHA-256 mismatch on {fname}"


def test_main_dataset_zero_leakage_and_trajectory_partition_isolation() -> None:
    traj_rows = list(csv.DictReader((MAIN_DIR / "avid_dq_trajectories.csv").open(encoding="utf-8")))
    assert len(traj_rows) == 48
    assert {r["noise_scenario"] for r in traj_rows} == {"stationary", "correlated", "burst", "drifting"}

    parts = {"train": set(), "val": set(), "test": set()}
    seeds = {"train": set(), "val": set(), "test": set()}
    for r in traj_rows:
        parts[r["partition"]].add(r["trajectory_id"])
        seeds[r["partition"]].add(int(r["seed"]))
    assert len(parts["train"]) == 24 and len(parts["val"]) == 8 and len(parts["test"]) == 16
    assert parts["train"].isdisjoint(parts["val"])
    assert parts["train"].isdisjoint(parts["test"])
    assert parts["val"].isdisjoint(parts["test"])
    assert seeds["train"].isdisjoint(seeds["test"])

    with open(MAIN_DIR / "avid_dq_inputs_shots.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert FORBIDDEN_INFERENCE_FIELDS.isdisjoint(set(reader.fieldnames or ()))

    with open(MAIN_DIR / "avid_dq_epochs_inputs.jsonl", "r", encoding="utf-8") as f:
        first_ep = json.loads(f.readline())
        assert FORBIDDEN_INFERENCE_FIELDS.isdisjoint(set(first_ep.keys()))
        assert len(first_ep["obs_82"]) == 82
        assert abs(sum(first_ep["obs_82"][42:58]) - 1.0) < 1e-4
        assert abs(sum(first_ep["obs_82"][58:74]) - 1.0) < 1e-4
