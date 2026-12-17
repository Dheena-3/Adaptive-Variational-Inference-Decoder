#!/usr/bin/env python3
"""End-to-End 6-Stage Orchestrator for AVID-DQ (Stage 0 -> Stage 1 -> Stage 2 Gate -> Stage 3 WPs -> Stage 4 Gate -> Stage 5 Reports)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra_path in (REPO_ROOT, REPO_ROOT / "research_tests"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from scripts.avid_dq.collect_dataset import collect_main_dataset
from scripts.avid_dq.generate_reports import write_all_reports_and_manifest
from scripts.avid_dq.provenance import collect_dq_provenance, enforce_gcs_execution, load_avid_dq_configs
from scripts.avid_dq.validate_dataset import validate_cross_wp_consistency, validate_main_dataset
from scripts.avid_dq.wp1_covariance import run_wp1
from scripts.avid_dq.wp2_benchmarking import run_wp2
from scripts.avid_dq.wp3_complexity import run_wp3


def run_pipeline(
    *,
    dataset_root: Path,
    raw_root: Path,
    num_rounds: int | None = None,
    trajectories_per_scenario: int | None = None,
    window_rounds: int | None = None,
    duration_seconds: float = 0.0,
    require_clean: bool = False,
    allow_local_dev: bool = False,
) -> dict:
    t0 = time.monotonic()
    exec_ctx = enforce_gcs_execution(allow_local_dev=allow_local_dev)
    logs_dir = dataset_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "pipeline_execution.log"

    logger = logging.getLogger("avid_dq.pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(fh)

    # Stage 0: Config, Git & Toolchain Provenance
    cfgs = load_avid_dq_configs(REPO_ROOT)
    prov = collect_dq_provenance(repo_root=REPO_ROOT, require_clean=require_clean)
    msg0 = f"[Stage 0] Provenance locked on git={prov['git']['git_commit'][:12]} env={exec_ctx}"
    logger.info(msg0); print(msg0, flush=True)

    main_dir = dataset_root / "main"
    wp1_dir = dataset_root / "wp1_covariance"
    wp2_dir = dataset_root / "wp2_benchmarking"
    wp3_dir = dataset_root / "wp3_complexity"

    # Stage 1: Pure Layer-1 Dataset Collection
    main_manifest = collect_main_dataset(
        out_dir=main_dir,
        raw_root=raw_root,
        num_rounds=num_rounds,
        trajectories_per_scenario=trajectories_per_scenario,
        window_rounds=window_rounds,
        duration_seconds=duration_seconds,
        allow_local_dev=allow_local_dev,
        log_path=log_path,
    )
    msg1 = f"[Stage 1] Collected {main_manifest['total_shots']} canonical shots across {main_manifest['trajectories']} trajectories"
    logger.info(msg1); print(msg1, flush=True)

    # Stage 2: Fail-Closed Data Integrity & Leakage Gate
    expected_scenarios = set(cfgs["scenario_matrix"]["scenarios"].keys())
    stage2_gate = validate_main_dataset(
        main_dir=main_dir,
        raw_dir=raw_root / "raw",
        schemas_dir=REPO_ROOT / "datasets" / "avid_dq_v1" / "schemas",
        expected_scenarios=expected_scenarios,
    )
    msg2 = f"[Stage 2] Integrity gate {stage2_gate['status']} ({stage2_gate['n_shots']} shots, splits={stage2_gate['partition_trajectory_counts']})"
    logger.info(msg2); print(msg2, flush=True)

    # Stage 3: Independent Work Packages (WP1 -> WP2 -> WP3)
    wp1_summary = run_wp1(main_dir=main_dir, out_dir=wp1_dir)
    logger.info("[Stage 3a] WP1 complete"); print("[Stage 3a] WP1 complete", flush=True)
    wp2_summary = run_wp2(main_dir=main_dir, out_dir=wp2_dir)
    logger.info("[Stage 3b] WP2 complete"); print("[Stage 3b] WP2 complete", flush=True)
    wp3_summary = run_wp3(main_dir=main_dir, wp1_summary=wp1_summary, wp2_summary=wp2_summary, out_dir=wp3_dir)
    logger.info("[Stage 3c] WP3 complete"); print("[Stage 3c] WP3 complete", flush=True)

    # Stage 4: Fail-Closed Cross-WP Consistency Gate
    stage4_gate = validate_cross_wp_consistency(wp1=wp1_summary, wp2=wp2_summary, wp3=wp3_summary)
    msg4 = f"[Stage 4] Cross-WP consistency gate {stage4_gate['status']} ({len(stage4_gate['checks'])} checks)"
    logger.info(msg4); print(msg4, flush=True)

    # Stage 5: Reports, Manifests & SHA256SUMS
    root_manifest = write_all_reports_and_manifest(
        dataset_root=dataset_root,
        main_manifest=main_manifest,
        wp1=wp1_summary,
        wp2=wp2_summary,
        wp3=wp3_summary,
    )
    elapsed = time.monotonic() - t0
    msg5 = f"[Stage 5 PASS] Indexed {root_manifest['artifact_count']} artifacts in {elapsed:.1f}s -> {dataset_root / 'manifests' / 'DATASET_MANIFEST.json'}"
    logger.info(msg5); print(msg5, flush=True)
    return {"main": main_manifest, "stage2": stage2_gate, "wp1": wp1_summary, "wp2": wp2_summary, "wp3": wp3_summary, "stage4": stage4_gate, "root_manifest": root_manifest}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 6-stage pure Layer-1 AVID-DQ qualification pipeline.")
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--raw-root", default="datasets/avid_dq_v1")
    ap.add_argument("--rounds-per-trajectory", type=int, default=None)
    ap.add_argument("--trajectories-per-scenario", type=int, default=None)
    ap.add_argument("--duration-seconds", type=float, default=1860.0)
    ap.add_argument("--require-clean", action="store_true")
    ap.add_argument("--allow-local-dev", action="store_true")
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    if not dataset_root.is_absolute():
        dataset_root = (REPO_ROOT / dataset_root).resolve()
    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = (REPO_ROOT / raw_root).resolve()

    run_pipeline(
        dataset_root=dataset_root,
        raw_root=raw_root,
        num_rounds=args.rounds_per_trajectory,
        trajectories_per_scenario=args.trajectories_per_scenario,
        duration_seconds=args.duration_seconds,
        require_clean=args.require_clean,
        allow_local_dev=args.allow_local_dev,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
