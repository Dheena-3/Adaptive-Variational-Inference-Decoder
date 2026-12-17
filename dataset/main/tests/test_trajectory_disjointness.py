"""Trajectory, seed, and scenario partition disjointness tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.validate_dataset import resolve_dataset_dirs_for_test


def test_partition_disjointness_and_intentional_holdout() -> None:
    ctx = resolve_dataset_dirs_for_test(REPO_ROOT)
    traj_rows = list(csv.DictReader((ctx["main_dir"] / "avid_dq_trajectories.csv").open(encoding="utf-8")))

    by_part = {"train": set(), "val": set(), "test": set()}
    seeds_by_part = {"train": set(), "val": set(), "test": set()}
    corr_families_by_part = {"train": set(), "val": set(), "test": set()}

    for r in traj_rows:
        pt = r["partition"]
        by_part[pt].add(r["trajectory_id"])
        seeds_by_part[pt].add(int(r["seed"]))
        if r["noise_scenario"] == "correlated":
            corr_families_by_part[pt].add(r["generator_family"])

    assert by_part["train"].isdisjoint(by_part["val"])
    assert by_part["train"].isdisjoint(by_part["test"])
    assert by_part["val"].isdisjoint(by_part["test"])
    assert seeds_by_part["train"].isdisjoint(seeds_by_part["val"])
    assert seeds_by_part["train"].isdisjoint(seeds_by_part["test"])
    assert seeds_by_part["val"].isdisjoint(seeds_by_part["test"])

    # Intentional correlated held-out pair must appear ONLY in test, never train/val
    assert corr_families_by_part["train"] == {"hot_pair"}
    assert corr_families_by_part["val"] == {"hot_pair"}
    assert corr_families_by_part["test"] == {"heldout_pair_12_67"}

    if ctx["is_full"]:
        assert len(by_part["train"]) == 48
        assert len(by_part["val"]) == 16
        assert len(by_part["test"]) == 32

    split_man = json.loads((ctx["raw_root"] / "manifests" / "split_manifest.json").read_text(encoding="utf-8"))
    assert split_man["partition_unit"] == "trajectory_id"
    assert sum(split_man["counts"].values()) == len(traj_rows)
