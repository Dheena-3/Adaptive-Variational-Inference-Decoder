"""Stage 2 (data integrity) and Stage 4 (cross-WP consistency) fail-closed validators."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from scripts.avid_dq.provenance import REPO_ROOT, sha256_file


class DatasetValidationError(RuntimeError):
    """Raised when an AVID-DQ integrity, leakage, schema, or consistency gate fails."""


FORBIDDEN_INFERENCE_FIELDS: Tuple[str, ...] = (
    "err_z",
    "err_x",
    "err_z_mask",
    "err_x_mask",
    "logical_z",
    "logical_x",
    "joint_logical_class",
    "ref_corr_z",
    "ref_corr_x",
    "readout_flip_x",
    "readout_flip_z",
    "physical_weight",
    "theta_true",
    "bayes_",
    "is_ambiguous",
)


def _check_no_forbidden_keys(fieldnames: Iterable[str], context: str) -> None:
    bad: List[str] = []
    for name in fieldnames:
        low = str(name).lower()
        for pat in FORBIDDEN_INFERENCE_FIELDS:
            if pat in low:
                bad.append(str(name))
                break
    if bad:
        raise DatasetValidationError(f"Truth leakage detected in {context}: forbidden columns={bad}")


def validate_main_dataset(
    main_dir: Path,
    raw_dir: Optional[Path] = None,
    schemas_dir: Optional[Path] = None,
    expected_scenarios: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Fail-closed Stage 2 data integrity, schema, separation, and split verification."""
    inputs_csv = main_dir / "avid_dq_inputs_shots.csv"
    truth_csv = main_dir / "avid_dq_truth_targets.csv"
    epochs_in_jsonl = main_dir / "avid_dq_epochs_inputs.jsonl"
    epochs_truth_jsonl = main_dir / "avid_dq_true_theta_epochs.jsonl"
    traj_csv = main_dir / "avid_dq_trajectories.csv"
    sha_json = main_dir / "dataset_sha256.json"

    for req in (inputs_csv, truth_csv, epochs_in_jsonl, epochs_truth_jsonl, traj_csv, sha_json):
        if not req.exists():
            raise DatasetValidationError(f"Missing required main dataset file: {req}")

    if schemas_dir is None:
        schemas_dir = REPO_ROOT / "datasets" / "avid_dq_v1" / "schemas"
    shots_schema = json.loads((schemas_dir / "shots_input_schema.json").read_text(encoding="utf-8"))
    truth_schema = json.loads((schemas_dir / "truth_targets_schema.json").read_text(encoding="utf-8"))
    obs82_schema = json.loads((schemas_dir / "epochs_obs82_schema.json").read_text(encoding="utf-8"))

    # 1. Verify hashes in dataset_sha256.json
    sha_payload = json.loads(sha_json.read_text(encoding="utf-8"))
    recorded_hashes = sha_payload.get("files", {})
    for fname, entry in recorded_hashes.items():
        fp = main_dir / fname
        if not fp.exists():
            raise DatasetValidationError(f"Hashed file missing from {main_dir}: {fname}")
        expected_hex = entry["sha256"] if isinstance(entry, dict) else str(entry)
        actual_hex = sha256_file(fp)
        if actual_hex != expected_hex:
            raise DatasetValidationError(f"SHA-256 mismatch for {fp}: expected {expected_hex}, got {actual_hex}")

    # 2. Verify input shots schema, ordering, leakage, and partition disjointness
    part_trajs: Dict[str, Set[str]] = {}
    part_seeds: Dict[str, Set[int]] = {}
    scenarios_seen: Set[str] = set()
    shot_keys: List[Tuple[int, str, int]] = []
    n_shots = 0

    with inputs_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        expected_in_cols = [f["name"] for f in shots_schema["fields"]]
        if list(reader.fieldnames) != expected_in_cols:
            raise DatasetValidationError(
                f"Input schema mismatch: got {list(reader.fieldnames)}, expected {expected_in_cols}"
            )
        _check_no_forbidden_keys(reader.fieldnames, str(inputs_csv))

        prev_rec_by_traj: Dict[str, int] = {}
        for idx, row in enumerate(reader):
            n_shots += 1
            if any(row[k] == "" or row[k].lower() in ("nan", "inf", "-inf") for k in expected_in_cols):
                raise DatasetValidationError(f"Missing or non-finite value at row={idx}")
            tid = row["trajectory_id"]
            part = row["partition"]
            scen = row["noise_scenario"]
            seed = int(row["seed"])
            r_idx = int(row["round_idx"])
            prev_r = prev_rec_by_traj.get(tid, -1)
            if r_idx != prev_r + 1:
                raise DatasetValidationError(f"Non-consecutive round_idx={r_idx} for {tid} after {prev_r}")
            prev_rec_by_traj[tid] = r_idx
            part_trajs.setdefault(part, set()).add(tid)
            part_seeds.setdefault(part, set()).add(seed)
            scenarios_seen.add(scen)
            shot_keys.append((row["record_id"], tid, r_idx))

    # 3. Verify truth targets row alignment and schema
    n_truth = 0
    with truth_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        expected_tr_cols = [f["name"] for f in truth_schema["fields"]]
        if list(reader.fieldnames) != expected_tr_cols:
            raise DatasetValidationError(
                f"Truth schema mismatch: got {list(reader.fieldnames)}, expected {expected_tr_cols}"
            )
        for idx, row in enumerate(reader):
            n_truth += 1
            if idx >= len(shot_keys):
                raise DatasetValidationError("Truth CSV has more rows than input CSV")
            key = (row["record_id"], row["trajectory_id"], int(row["round_idx"]))
            if key != shot_keys[idx]:
                raise DatasetValidationError(f"Shot alignment mismatch at row {idx}: {key} vs {shot_keys[idx]}")

    if n_truth != n_shots or n_shots == 0:
        raise DatasetValidationError(f"Shot count mismatch inputs={n_shots} truth={n_truth}")

    # 4. Disjointness across partitions
    parts = list(part_trajs.keys())
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            t_overlap = part_trajs[parts[i]] & part_trajs[parts[j]]
            s_overlap = part_seeds[parts[i]] & part_seeds[parts[j]]
            if t_overlap:
                raise DatasetValidationError(f"Trajectory overlap between {parts[i]} and {parts[j]}: {t_overlap}")
            if s_overlap:
                raise DatasetValidationError(f"Seed overlap between {parts[i]} and {parts[j]}: {s_overlap}")

    if expected_scenarios is not None and not expected_scenarios.issubset(scenarios_seen):
        raise DatasetValidationError(f"Missing scenarios: expected {expected_scenarios}, got {scenarios_seen}")

    # 5. Verify 82-D epochs and zero truth in epochs_inputs
    obs_dim = int(obs82_schema["obs_82_dim"])
    param_dim = int(obs82_schema["noise_param_dim"])
    n_epochs_in = 0
    with epochs_in_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            n_epochs_in += 1
            _check_no_forbidden_keys(obj.keys(), str(epochs_in_jsonl))
            obs = obj.get("obs_82", [])
            if len(obs) != obs_dim or not np.all(np.isfinite(np.asarray(obs, dtype=np.float64))):
                raise DatasetValidationError(f"Invalid obs_82 at epoch line {n_epochs_in}")

    n_epochs_tr = 0
    with epochs_truth_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            n_epochs_tr += 1
            if len(obj.get("true_theta_z_21", [])) != param_dim:
                raise DatasetValidationError(f"Invalid true_theta_z_21 at epoch line {n_epochs_tr}")
    if n_epochs_in != n_epochs_tr:
        raise DatasetValidationError(f"Epoch count mismatch: inputs={n_epochs_in} truth={n_epochs_tr}")

    # 6. Verify raw shards if present
    raw_count = 0
    if raw_dir is not None and raw_dir.exists():
        for gz_path in sorted(raw_dir.glob("*/*.jsonl.gz")):
            with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
                for _ in gz:
                    raw_count += 1

    return {
        "status": "PASS",
        "n_shots": n_shots,
        "n_trajectories": sum(len(v) for v in part_trajs.values()),
        "n_epochs": n_epochs_in,
        "scenarios": sorted(scenarios_seen),
        "partition_trajectory_counts": {k: len(v) for k, v in sorted(part_trajs.items())},
        "raw_gz_lines": raw_count,
    }


def validate_cross_wp_consistency(
    wp1: Dict[str, Any],
    wp2: Dict[str, Any],
    wp3: Dict[str, Any],
) -> Dict[str, Any]:
    """Stage 4 cross-work-package consistency verification."""
    profile = wp1["structural_profile"]
    audit = wp2["integrity_audit"]
    power = wp2["power_and_ess"]
    candidates = wp3["candidate_rankings"]

    checks: List[Tuple[str, bool, str]] = [
        (
            "shot_count_consistent",
            int(profile["total_records"]) == int(audit["total_records"]),
            f"wp1={profile['total_records']} wp2={audit['total_records']}",
        ),
        (
            "trajectory_count_consistent",
            int(profile["independent_trajectories"]) == int(audit["independent_trajectories"]),
            f"wp1={profile['independent_trajectories']} wp2={audit['independent_trajectories']}",
        ),
        (
            "epoch_count_consistent",
            int(profile["total_epochs"]) == int(audit["total_epochs"]),
            f"wp1={profile['total_epochs']} wp2={audit['total_epochs']}",
        ),
        (
            "zero_truth_leakage_in_audit",
            bool(audit["truth_leakage_clean"]),
            f"leakage_clean={audit['truth_leakage_clean']}",
        ),
        (
            "zero_split_overlap_in_audit",
            int(audit["trajectory_split_overlaps"]) == 0 and int(audit["seed_split_overlaps"]) == 0,
            f"overlaps={audit['trajectory_split_overlaps']}/{audit['seed_split_overlaps']}",
        ),
        (
            "ess_separation_enforced",
            0.0 < float(power["kish_ess_shots"]) <= float(profile["total_records"])
            and float(power["geyer_ess_shots"]) > 0.0,
            f"kish={power['kish_ess_shots']:.2f}, geyer={power['geyer_ess_shots']:.2f}",
        ),
        (
            "no_predetermined_models_policy",
            bool(wp3.get("predetermined_models_allowed") is False and len(candidates) >= 4),
            f"candidates={len(candidates)}",
        ),
    ]

    failed = [name for name, ok, _ in checks if not ok]
    if failed:
        raise DatasetValidationError(f"Cross-WP consistency gate failed: {failed}")

    return {
        "status": "PASS",
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks],
    }


_SMOKE_RUN_DIRS: Optional[Dict[str, Any]] = None


def resolve_dataset_dirs_for_test(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Return paths to committed full `dataset/` on C_results/GCS, or generate one cached smoke run on C_code."""
    global _SMOKE_RUN_DIRS
    ds_root = repo_root / "dataset"
    full_flag = (ds_root / "main" / "dataset_sha256.json").is_file() and (
        ds_root / "wp3_complexity" / "results" / "wp3_complexity_summary.json"
    ).is_file()
    if full_flag:
        return {
            "is_full": True,
            "dataset_root": ds_root,
            "raw_root": repo_root / "datasets" / "avid_dq_v1",
            "main_dir": ds_root / "main",
            "wp1_dir": ds_root / "wp1_covariance",
            "wp2_dir": ds_root / "wp2_benchmarking",
            "wp3_dir": ds_root / "wp3_complexity",
            "expected_trajectories": 96,
            "expected_rounds": 4096,
        }

    if _SMOKE_RUN_DIRS is not None and (_SMOKE_RUN_DIRS["main_dir"] / "dataset_sha256.json").is_file():
        return _SMOKE_RUN_DIRS

    import atexit
    import shutil
    import tempfile
    from scripts.run_avid_dq_pipeline import run_pipeline

    tmp_dir = Path(tempfile.mkdtemp(prefix="avid_dq_pytest_smoke_"))
    atexit.register(lambda: shutil.rmtree(tmp_dir, ignore_errors=True))
    smoke_ds = tmp_dir / "dataset"
    smoke_raw = tmp_dir / "datasets" / "avid_dq_v1"
    run_pipeline(
        dataset_root=smoke_ds,
        raw_root=smoke_raw,
        num_rounds=512,
        trajectories_per_scenario=4,
        window_rounds=64,
        duration_seconds=0.0,
        require_clean=False,
        allow_local_dev=True,
    )
    _SMOKE_RUN_DIRS = {
        "is_full": False,
        "dataset_root": smoke_ds,
        "raw_root": smoke_raw,
        "main_dir": smoke_ds / "main",
        "wp1_dir": smoke_ds / "wp1_covariance",
        "wp2_dir": smoke_ds / "wp2_benchmarking",
        "wp3_dir": smoke_ds / "wp3_complexity",
        "expected_trajectories": 16,
        "expected_rounds": 512,
    }
    return _SMOKE_RUN_DIRS

