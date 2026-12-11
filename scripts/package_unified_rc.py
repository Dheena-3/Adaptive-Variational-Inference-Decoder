#!/usr/bin/env python3
"""Generate RELEASE_MANIFEST.json and RESULTS/manifest.csv for release/AVID_UNIFIED_RC_2026-12-11."""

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
RC_DIR = REPO_ROOT / "release" / "AVID_UNIFIED_RC_2026-12-11"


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Build AVID_UNIFIED_RC_2026-12-11 release manifest and CSV index.")
    ap.add_argument("--code-commit", required=True, help="Exact 40-char C_code SHA verified on GCS")
    ap.add_argument("--results-commit", default="pending_C_results", help="Results archive commit SHA (or pending_C_results)")
    args = ap.parse_args()

    results_csv_path = RC_DIR / "RESULTS" / "manifest.csv"
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)

    globs = [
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
    seen: set[Path] = set()
    rows: list[tuple[str, str, int, str]] = []
    for cat, pat in globs:
        for p in sorted(REPO_ROOT.glob(pat)):
            if not p.is_file() or p in seen:
                continue
            seen.add(p)
            rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
            rows.append((cat, rel, p.stat().st_size, sha256_file(p)))

    with open(results_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "path", "bytes", "sha256"])
        for row in rows:
            w.writerow(row)

    ckpt_v2 = REPO_ROOT / "checkpoints" / "v2" / "r2d2_v2_trained.bin"
    exp_yaml = REPO_ROOT / "research_tests" / "configs" / "experiment_matrix.yaml"
    g5_path = REPO_ROOT / "V2-logs" / "g5_dual_clone_hashes.json"
    soak_path = REPO_ROOT / "research_tests" / "results" / "json" / "long_horizon_soak_summary.json"

    g5_data = json.loads(g5_path.read_text(encoding="utf-8")) if g5_path.is_file() else {}
    soak_data = json.loads(soak_path.read_text(encoding="utf-8")) if soak_path.is_file() else {}

    manifest = {
        "release_tag": "AVID_UNIFIED_RC_2026-12-11",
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
        "boundary": "Simulation-only (native Verilator RTL + C++ daemon + QEMU ARM/ARM64 guests at d=3; no physical FPGA board claims).",
    }
    out_json = RC_DIR / "RELEASE_MANIFEST.json"
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {out_json.relative_to(REPO_ROOT)} and {results_csv_path.relative_to(REPO_ROOT)} ({len(rows)} artifacts indexed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
