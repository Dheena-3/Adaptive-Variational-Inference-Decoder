#!/usr/bin/env python3
"""End-to-End Orchestrator for AVID Data Collection + AVID-DQ (WP1, WP2, WP3) & Reporting."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra_path in (REPO_ROOT, REPO_ROOT / "research_tests"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from common.provenance import collect_git_provenance
from scripts.avid_dq.collect_dataset import collect_main_dataset
from scripts.avid_dq.generate_reports import write_all_reports_and_manifest
from scripts.avid_dq.wp1_covariance import run_wp1
from scripts.avid_dq.wp2_benchmarking import run_wp2
from scripts.avid_dq.wp3_complexity import run_wp3


def main() -> int:
    ap = argparse.ArgumentParser(description="Run longer-duration data collection and AVID-DQ WP1-WP3 suite.")
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--rounds-per-trajectory", type=int, default=4096)
    ap.add_argument("--with-rtl-daemon", action="store_true")
    ap.add_argument("--require-clean", action="store_true")
    args = ap.parse_args()

    prov = collect_git_provenance(repo_root=REPO_ROOT, require_clean=args.require_clean)
    dataset_root = (REPO_ROOT / args.dataset_root).resolve()
    main_dir = dataset_root / "main"
    wp1_dir = dataset_root / "wp1_covariance"
    wp2_dir = dataset_root / "wp2_benchmarking"
    wp3_dir = dataset_root / "wp3_complexity"

    print(f"[AVID-DQ] Starting pipeline on git={prov['git_commit'][:12]} clean={prov['working_tree_clean']}")
    main_manifest = collect_main_dataset(
        out_dir=main_dir,
        num_rounds=args.rounds_per_trajectory,
        use_rtl_daemon=args.with_rtl_daemon,
    )
    wp1_summary = run_wp1(main_dir=main_dir, out_dir=wp1_dir)
    wp2_summary = run_wp2(main_dir=main_dir, out_dir=wp2_dir)
    wp3_summary = run_wp3(main_dir=main_dir, wp1_summary=wp1_summary, wp2_summary=wp2_summary, out_dir=wp3_dir)
    root_manifest = write_all_reports_and_manifest(
        dataset_root=dataset_root,
        main_manifest=main_manifest,
        wp1=wp1_summary,
        wp2=wp2_summary,
        wp3=wp3_summary,
    )
    print(f"[AVID-DQ PASS] Indexed {root_manifest['artifact_count']} artifacts in {dataset_root / 'DATASET_MANIFEST.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
