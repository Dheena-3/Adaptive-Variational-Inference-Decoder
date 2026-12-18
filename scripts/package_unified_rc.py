#!/usr/bin/env python3
"""Generate RELEASE_MANIFEST.json and RESULTS/manifest.csv for AVID release candidate bundles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RELEASE_TAG = "AVID_UNIFIED_RC_2026-12-11"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tool_first_line(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True).strip()
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "not_installed"


def _is_skipped_path(p: Path) -> bool:
    bad_parts = {"__pycache__", ".pytest_cache", "tests"}
    return any(part in bad_parts for part in p.parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build AVID release candidate manifest and CSV index.")
    ap.add_argument("--release-tag", default=DEFAULT_RELEASE_TAG, help="Release tag/folder under release/")
    ap.add_argument("--code-commit", required=True, help="Exact 40-char C_code SHA verified on GCS")
    ap.add_argument("--results-commit", default="pending_C_results", help="Results archive commit SHA (or pending_C_results)")
    args = ap.parse_args()

    rc_dir = REPO_ROOT / "release" / args.release_tag
    results_csv_path = rc_dir / "RESULTS" / "manifest.csv"
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)

    globs: list[tuple[str, str]] = [
        ("campaign", "research_tests/results/json/*.json"),
        ("campaign_raw", "research_tests/results/raw/*.jsonl"),
        ("campaign_tables", "research_tests/results/tables/*.csv"),
        ("reports", "research_tests/results/reports/*.md"),
        ("reports", "research_tests/results/AVID_Publication_Gate_Report.md"),
        ("waveforms", "research_tests/results/waveforms/*.vcd"),
        ("figures", "research_tests/results/figures/*.png"),
        ("figures", "research_tests/results/figures/07_logical_oracle_calibration/*.png"),
        ("plots", "research_tests/results/plots/*.png"),
        ("v2_logs", "V2-logs/*.md"),
        ("v2_logs", "V2-logs/*.json"),
        ("v2_logs", "V2-logs/logs/*.md"),
        ("v2_logs", "V2-logs/logs/*.json"),
        ("v2_logs", "V2-logs/logs/*.log"),
        ("v2_plots", "V2-logs/plots/*.png"),
    ]

    include_m2 = args.release_tag >= "AVID_UNIFIED_RC_2026-12-18"
    if include_m2:
        globs.extend(
            [
                ("checkpoints_v2", "checkpoints/v2/*"),
                ("avid_dq_configs", "configs/avid_dq/*.yaml"),
                ("training_configs", "training/configs/*.json"),
                ("datasets_avid_dq_v1", "datasets/avid_dq_v1/manifests/*.json"),
                ("datasets_avid_dq_v1", "datasets/avid_dq_v1/schemas/*.json"),
                ("datasets_avid_dq_v1", "datasets/avid_dq_v1/metadata/*"),
                ("datasets_avid_dq_v1_raw", "datasets/avid_dq_v1/raw/*/*.jsonl.gz"),
                ("dataset_root", "dataset/README.md"),
                ("dataset_root", "dataset/DATASET_MANIFEST.json"),
                ("dataset_main", "dataset/main/*"),
                ("dataset_manifests", "dataset/manifests/*"),
                ("dataset_reports", "dataset/reports/*.md"),
                ("dataset_wp1", "dataset/wp1_covariance/**/*"),
                ("dataset_wp2", "dataset/wp2_benchmarking/**/*"),
                ("dataset_wp3", "dataset/wp3_complexity/**/*"),
                ("dataset_wp4", "dataset/wp4_google_external_validation/**/*"),
                ("dataset_wp5", "dataset/wp5_six_model_ablation/**/*"),
            ]
        )

    seen: set[Path] = set()
    rows: list[tuple[str, str, int, str]] = []
    for cat, pat in globs:
        for p in sorted(REPO_ROOT.glob(pat)):
            if not p.is_file() or p in seen or (include_m2 and _is_skipped_path(p.relative_to(REPO_ROOT))):
                continue
            seen.add(p)
            rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
            rows.append((cat, rel, p.stat().st_size, sha256_file(p)))

    with open(results_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["category", "path", "bytes", "sha256"])
        for row in rows:
            w.writerow(row)

    ckpt_v2 = REPO_ROOT / "checkpoints" / "v2" / "r2d2_v2_trained.bin"
    exp_yaml = REPO_ROOT / "research_tests" / "configs" / "experiment_matrix.yaml"
    g5_path = REPO_ROOT / "V2-logs" / "g5_dual_clone_hashes.json"
    soak_path = REPO_ROOT / "research_tests" / "results" / "json" / "long_horizon_soak_summary.json"

    g5_data = json.loads(g5_path.read_text(encoding="utf-8")) if g5_path.is_file() else {}
    soak_data = json.loads(soak_path.read_text(encoding="utf-8")) if soak_path.is_file() else {}

    manifest: dict[str, object] = {
        "release_tag": args.release_tag,
        "milestone": (
            "M2: Dec 14-18 Dataset, ML & Handover (RC 2026-12-18)"
            if include_m2
            else "M1: Dec 5-11 Integration & Freeze (RC 2026-12-11)"
        ),
        "branch": "AVID_EPJ_Patches",
        "frozen_code_commit": args.code_commit,
        "archive_results_commit": args.results_commit,
        "r2d2_v2_checkpoint": {
            "path": "checkpoints/v2/r2d2_v2_trained.bin",
            "bytes": ckpt_v2.stat().st_size,
            "sha256": sha256_file(ckpt_v2),
        },
        "experiment_matrix_sha256": sha256_file(exp_yaml),
        "controller_modes": [
            "static",
            "joint_dp_proj",
            "avid_r2d2",
            "calibrated(veto|hybrid_a|hybrid_ab)",
        ],
        "g5_dual_clone_reproduction": {
            "frozen_commit": g5_data.get("frozen_commit"),
            "all_pass_and_byte_identical": g5_data.get("all_pass_and_byte_identical"),
            "tests": g5_data.get("tests", []),
        },
        "long_horizon_soak_summary": {
            "duration_seconds": soak_data.get("duration_seconds"),
            "total_rounds": soak_data.get("total_rounds"),
            "all_segments_reconciled": soak_data.get("all_segments_reconciled"),
        },
        "indexed_result_artifacts": len(rows),
        "results_manifest_csv_sha256": sha256_file(results_csv_path),
        "toolchains": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "verilator": tool_first_line(["verilator", "--version"]),
            "cmake": tool_first_line(["cmake", "--version"]),
            "gxx": tool_first_line(["g++", "--version"]),
        },
        "boundary": "Simulation-only (native Verilator RTL + C++ daemon + QEMU ARM/ARM64 guests at d=3; Google Sycamore WP4/WP5 evaluation on public experimental shots; no physical FPGA board claims).",
    }

    if include_m2:
        ds_man_path = REPO_ROOT / "dataset" / "DATASET_MANIFEST.json"
        wp4_sum_path = REPO_ROOT / "dataset" / "wp4_google_external_validation" / "results" / "wp4_validation_summary.json"
        wp5_sum_path = REPO_ROOT / "dataset" / "wp5_six_model_ablation" / "results" / "wp5_ablation_summary.json"
        ds_man = json.loads(ds_man_path.read_text(encoding="utf-8")) if ds_man_path.is_file() else {}
        wp4_sum = json.loads(wp4_sum_path.read_text(encoding="utf-8")) if wp4_sum_path.is_file() else {}
        wp5_sum = json.loads(wp5_sum_path.read_text(encoding="utf-8")) if wp5_sum_path.is_file() else {}
        manifest["avid_dq_dataset"] = {
            "dataset_version": ds_man.get("dataset_version"),
            "source_layer": ds_man.get("source_layer"),
            "source_git_commit": ds_man.get("git_commit"),
            "dataset_artifact_count": ds_man.get("artifact_count"),
        }
        manifest["wp4_google_external_validation"] = {
            "google_dataset": wp4_sum.get("google_dataset"),
            "google_experiments_count": wp4_sum.get("google_experiments_count"),
            "google_test_shots_total": wp4_sum.get("google_test_shots_total"),
            "wp4_code_commit": wp4_sum.get("git_commit"),
        }
        manifest["wp5_six_model_ablation"] = {
            "schema_version": wp5_sum.get("schema_version"),
            "wp5_code_commit": wp5_sum.get("git_commit"),
            "elapsed_seconds": wp5_sum.get("elapsed_seconds"),
            "peak_rss_mb": wp5_sum.get("peak_rss_mb"),
        }

    out_json = rc_dir / "RELEASE_MANIFEST.json"
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {out_json.relative_to(REPO_ROOT)} and {results_csv_path.relative_to(REPO_ROOT)} ({len(rows)} artifacts indexed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
