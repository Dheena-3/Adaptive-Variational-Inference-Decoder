"""Mandatory Git, Checkpoint, Configuration & Toolchain Provenance (`provenance.py`)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from typing import Any, Dict, Optional
import numpy as np
import scipy

from common.paths import REPO_ROOT


def sha256_file(path: Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_canonical_json(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def collect_git_provenance(
    repo_root: Path = REPO_ROOT,
    require_clean: bool = False,
) -> Dict[str, Any]:
    """Retrieve exact 40-char Git SHA, branch, and working-tree cleanliness."""
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
            stderr=subprocess.PIPE,
        )
    except Exception as exc:
        raise RuntimeError(f"Mandatory Git provenance failed in {repo_root}: {exc}") from exc

    if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha.lower()):
        raise RuntimeError(f"Invalid Git commit SHA retrieved: {sha!r}")

    porcelain_lines = [ln for ln in porcelain.splitlines() if ln.strip()]
    dirty_paths = []
    for ln in porcelain_lines:
        path_part = ln[3:].strip() if len(ln) > 3 else ln.strip()
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1].strip()
        dirty_paths.append(path_part.strip('"'))

    generated_prefixes = (
        "research_tests/results/",
        "research_tests/logs/",
        "V2-logs/",
        "tests/unit/artifacts/",
        "dataset/main/avid_dq_",
        "dataset/main/dataset_sha256.json",
        "dataset/DATASET_MANIFEST.json",
        "dataset/README.md",
        "dataset/reports/",
        "dataset/manifests/",
        "dataset/logs/",
        "dataset/wp1_covariance/results/",
        "dataset/wp1_covariance/plots/",
        "dataset/wp1_covariance/logs/",
        "dataset/wp1_covariance/WP1_REPORT.md",
        "dataset/wp2_benchmarking/results/",
        "dataset/wp2_benchmarking/plots/",
        "dataset/wp2_benchmarking/logs/",
        "dataset/wp2_benchmarking/WP2_REPORT.md",
        "dataset/wp3_complexity/results/",
        "dataset/wp3_complexity/plots/",
        "dataset/wp3_complexity/logs/",
        "dataset/wp3_complexity/WP3_REPORT.md",
        "dataset/wp4_google_external_validation/results/",
        "dataset/wp4_google_external_validation/plots/",
        "dataset/wp4_google_external_validation/logs/",
        "dataset/wp4_google_external_validation/reports/",
        "datasets/avid_dq_v1/raw/",
        "datasets/avid_dq_v1/manifests/",
        "datasets/avid_dq_v1/metadata/collection_log.json",
    )
    source_dirty_paths = [p for p in dirty_paths if not p.startswith(generated_prefixes)]

    raw_clean = len(dirty_paths) == 0
    clean = len(source_dirty_paths) == 0
    diff_sha = None
    if not raw_clean:
        diff_raw = subprocess.check_output(["git", "-C", str(repo_root), "diff", "HEAD"], stderr=subprocess.PIPE)
        diff_sha = hashlib.sha256(diff_raw).hexdigest()
    if require_clean and not clean:
        raise RuntimeError(
            f"Dirty working tree rejected under require_clean=True "
            f"(source_dirty={source_dirty_paths[:5]}, diff_sha256={diff_sha})"
        )

    return {
        "git_commit": sha,
        "git_branch": branch,
        "working_tree_clean": bool(clean),
        "raw_working_tree_clean": bool(raw_clean),
        "dirty_diff_sha256": diff_sha if not clean else None,
    }


def collect_toolchain_versions() -> Dict[str, str]:
    verilator_ver = "not_installed"
    try:
        out = subprocess.check_output(["verilator", "--version"], text=True, stderr=subprocess.DEVNULL).strip()
        if out:
            verilator_ver = out.splitlines()[0]
    except Exception:
        pass
    gxx_ver = "not_installed"
    try:
        out = subprocess.check_output(["g++", "--version"], text=True, stderr=subprocess.DEVNULL).strip()
        if out:
            gxx_ver = out.splitlines()[0]
    except Exception:
        pass
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "verilator_version": verilator_ver,
        "gxx_version": gxx_ver,
        "hostname": platform.node(),
    }


def create_experiment_manifest(
    *,
    experiment_id: str,
    run_id: str,
    random_seed: int,
    experiment_parameters: Dict[str, Any],
    trial_count: int,
    checkpoint_path: Path,
    resolved_config: Dict[str, Any],
    stimulus_generator_version: str,
    simulator_version: str,
    repo_root: Path = REPO_ROOT,
    require_clean_git: bool = False,
) -> Dict[str, Any]:
    """Construct schema-compliant `experiment_manifest.json` before campaign execution."""
    git_info = collect_git_provenance(repo_root=repo_root, require_clean=require_clean_git)
    tools = collect_toolchain_versions()
    return {
        "experiment_id": str(experiment_id),
        "run_id": str(run_id),
        "git_commit": git_info["git_commit"],
        "git_branch": git_info["git_branch"],
        "working_tree_clean": git_info["working_tree_clean"],
        "dirty_diff_sha256": git_info["dirty_diff_sha256"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "configuration_sha256": sha256_canonical_json(resolved_config),
        "stimulus_generator_version": str(stimulus_generator_version),
        "simulator_version": str(simulator_version),
        "verilator_version": tools["verilator_version"],
        "python_version": tools["python_version"],
        "numpy_version": tools["numpy_version"],
        "scipy_version": tools["scipy_version"],
        "hostname": tools["hostname"],
        "random_seed": int(random_seed),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_parameters": dict(experiment_parameters),
        "trial_count": int(trial_count),
    }
