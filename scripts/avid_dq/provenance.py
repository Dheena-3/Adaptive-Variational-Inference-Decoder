"""Provenance, config loading, hashing, and GCS execution guards for AVID-DQ."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        obj = yaml.safe_load(fh)
    return dict(obj or {})


def load_avid_dq_configs(repo_root: Path = REPO_ROOT) -> Dict[str, Dict[str, Any]]:
    cfg_dir = repo_root / "configs" / "avid_dq"
    names = [
        "dataset_generation",
        "scenario_matrix",
        "split_policy",
        "feature_schema",
        "statistical_policy",
        "covariance_policy",
        "benchmarking_policy",
        "complexity_policy",
        "power_analysis",
        "gcs_execution",
    ]
    loaded: Dict[str, Dict[str, Any]] = {}
    for name in names:
        p = cfg_dir / f"{name}.yaml"
        if not p.exists():
            raise FileNotFoundError(f"Missing required AVID-DQ config: {p}")
        loaded[name] = load_yaml(p)
    return loaded


def is_gcs_environment() -> bool:
    """Detect Google Cloud Shell or explicit GCS execution context."""
    return bool(
        os.environ.get("CLOUD_SHELL")
        or os.environ.get("DEVSHELL_PROJECT_ID")
        or os.environ.get("AVID_DQ_EXECUTION_CONTEXT") == "gcs"
    )


def enforce_gcs_execution(allow_local_dev: bool = False) -> str:
    """Fail closed if a full production run is attempted locally outside GCS."""
    if is_gcs_environment():
        return "gcs_cloud_shell"
    if allow_local_dev or os.environ.get("AVID_DQ_ALLOW_LOCAL_SMOKE") == "1":
        return "local_smoke_override"
    raise RuntimeError(
        "AVID-DQ full dataset collection and WP analysis must run on Google Cloud Shell (GCS). "
        "Use `bash scripts/run_avid_dq_gcs.sh`."
    )


def collect_dq_provenance(
    repo_root: Path = REPO_ROOT,
    require_clean: bool = False,
) -> Dict[str, Any]:
    import subprocess
    import numpy as np
    import scipy

    def _git_out(*args: str) -> str:
        try:
            return subprocess.check_output(["git", "-C", str(repo_root), *args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    sha = _git_out("rev-parse", "HEAD")
    branch = _git_out("rev-parse", "--abbrev-ref", "HEAD")
    status_lines = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).splitlines()
    dirty_paths = []
    for ln in status_lines:
        path_part = ln[3:].strip() if len(ln) > 3 else ln.strip()
        if " -> " in path_part:
            path_part = path_part.split(" -> ", 1)[1].strip()
        dirty_paths.append(path_part.strip('"'))

    generated_prefixes = (
        "research_tests/results/", "research_tests/logs/", "V2-logs/", "tests/unit/artifacts/",
        "dataset/main/avid_dq_", "dataset/main/dataset_sha256.json", "dataset/DATASET_MANIFEST.json",
        "dataset/README.md", "dataset/reports/", "dataset/manifests/", "dataset/logs/",
        "dataset/wp1_covariance/results/", "dataset/wp1_covariance/plots/", "dataset/wp1_covariance/logs/", "dataset/wp1_covariance/WP1_REPORT.md",
        "dataset/wp2_benchmarking/results/", "dataset/wp2_benchmarking/plots/", "dataset/wp2_benchmarking/logs/", "dataset/wp2_benchmarking/WP2_REPORT.md",
        "dataset/wp3_complexity/results/", "dataset/wp3_complexity/plots/", "dataset/wp3_complexity/logs/", "dataset/wp3_complexity/WP3_REPORT.md",
        "dataset/wp4_google_external_validation/results/", "dataset/wp4_google_external_validation/plots/", "dataset/wp4_google_external_validation/logs/", "dataset/wp4_google_external_validation/reports/",
        "datasets/avid_dq_v1/raw/", "datasets/avid_dq_v1/manifests/", "datasets/avid_dq_v1/metadata/collection_log.json",
    )
    source_dirty = [p for p in dirty_paths if not p.startswith(generated_prefixes)]
    raw_clean = len(dirty_paths) == 0
    clean = len(source_dirty) == 0
    diff_sha = None
    if not raw_clean:
        diff_raw = subprocess.check_output(["git", "-C", str(repo_root), "diff", "HEAD"], stderr=subprocess.PIPE)
        diff_sha = sha256_bytes(diff_raw)
    if require_clean and not clean:
        raise RuntimeError(f"Dirty working tree rejected under require_clean=True (source_dirty={source_dirty[:5]}, diff_sha256={diff_sha})")

    git_info = {
        "git_commit": sha,
        "git_branch": branch,
        "working_tree_clean": bool(clean),
        "raw_working_tree_clean": bool(raw_clean),
        "dirty_diff_sha256": diff_sha if not clean else None,
    }
    toolchain = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "hostname": platform.node(),
    }

    cfg_hashes: Dict[str, str] = {}
    cfg_dir = repo_root / "configs" / "avid_dq"
    for p in sorted(cfg_dir.glob("*.yaml")):
        cfg_hashes[str(p.relative_to(repo_root))] = sha256_file(p)

    schema_hashes: Dict[str, str] = {}
    schema_dir = repo_root / "datasets" / "avid_dq_v1" / "schemas"
    if schema_dir.exists():
        for p in sorted(schema_dir.glob("*.json")):
            schema_hashes[str(p.relative_to(repo_root))] = sha256_file(p)

    return {
        "schema_version": "avid-dq-provenance-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_environment": "gcs_cloud_shell" if is_gcs_environment() else "non_gcs",
        "platform": platform.platform(),
        "git": git_info,
        "toolchain": toolchain,
        "config_sha256": cfg_hashes,
        "schema_sha256": schema_hashes,
    }
