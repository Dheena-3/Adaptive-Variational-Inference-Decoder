#!/usr/bin/env python3
"""Principal Matched Decoder Comparison Runner for Frozen M2 Handover (Week 3).

Single runnable command comparing:
  - static        (baseline static decoder)
  - joint_dp_proj (estimator-only + pair projection)
  - avid_r2d2     (frozen 82-D R2D2 V2 policy, uncalibrated)
and optionally (--include-calibrated) calibrated variants:
  - avid_r2d2+veto256
  - avid_r2d2+hybrid_a256
  - avid_r2d2+hybrid_ab256
  - joint_dp_proj+hybrid_ab256

Outputs (in --out-dir):
  - results.jsonl         (one record per scenario x mode x seed)
  - summary.csv           (per-scenario x mode mean LER, static LER, paired diff vs static & joint_dp_proj, 5000x bootstrap 95% CI)
  - COMPARISON_SUMMARY.md (human-readable scorecard with exact provenance & hashes)
  - sha256_manifest.json  (git commit, binary SHA-256s, checkpoint SHA-256, output SHA-256s)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DAEMON = REPO_ROOT / "software" / "build_native" / "avid_daemon"
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "v2" / "r2d2_v2_trained.bin"
DEFAULT_OUT = REPO_ROOT / "release" / "AVID_UNIFIED_RC_2026-12-18" / "HANDOVER_WEEK3" / "principal_comparison"

DEFAULT_SCENARIOS = [
    "correlated_noise",
    "heldout_multi_pair_12_67",
    "alias_single_hot_matched",
    "heldout_alias_single_08",
]

MODE_SPECS: dict[str, dict[str, Any]] = {
    "static": {"controller_mode": "static", "labels": 0, "rule": "veto"},
    "joint_dp_proj": {"controller_mode": "joint_dp_proj", "labels": 0, "rule": "veto"},
    "avid_r2d2": {"controller_mode": "avid_r2d2", "labels": 0, "rule": "veto"},
    "joint_dp_proj+veto256": {"controller_mode": "joint_dp_proj", "labels": 256, "rule": "veto"},
    "joint_dp_proj+hybrid_a256": {"controller_mode": "joint_dp_proj", "labels": 256, "rule": "hybrid_a"},
    "joint_dp_proj+hybrid_ab256": {"controller_mode": "joint_dp_proj", "labels": 256, "rule": "hybrid_ab"},
    "avid_r2d2+veto256": {"controller_mode": "avid_r2d2", "labels": 256, "rule": "veto"},
    "avid_r2d2+hybrid_a256": {"controller_mode": "avid_r2d2", "labels": 256, "rule": "hybrid_a"},
    "avid_r2d2+hybrid_ab256": {"controller_mode": "avid_r2d2", "labels": 256, "rule": "hybrid_ab"},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_bridge() -> Path:
    for cand in (
        REPO_ROOT / "emulator" / "bridge" / "build" / "avid_cosim_bridge",
        REPO_ROOT / "emulator" / "verilator" / "models" / "avid_cosim_bridge",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("avid_cosim_bridge not found in emulator/bridge/build or emulator/verilator/models")


def detect_bridge_mode(bridge_bin: Path) -> str:
    probe = subprocess.run(
        [str(bridge_bin), "--require-native-rtl", "--socket", "/tmp/avid_probe_nonexistent_check.sock"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    combined = (probe.stdout or "") + "\n" + (probe.stderr or "")
    if "compiled with fallback model" in combined:
        return "cpp_cycle_exact_reference_fallback"
    return "native_verilator_rtl"


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    n_boot: int = 5000,
    seed: int = 20261221,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% percentile CI on mean(vals_a - vals_b) in percentage points."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired arrays must have identical non-empty shape")
    diff_pp = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff_pp.size, size=(n_boot, diff_pp.size))
    boots = diff_pp[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(diff_pp.mean()), float(lo), float(hi)


def git_rev_parse(ref: str) -> str:
    res = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", ref], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _wait_for_socket(br: subprocess.Popen[str], sock: Path, deadline_s: float = 30.0) -> None:
    end = time.monotonic() + deadline_s
    while not sock.exists():
        rc = br.poll()
        if rc is not None:
            err = (br.stderr.read() if br.stderr else "").strip()
            raise RuntimeError(f"bridge exited ({rc}) before creating {sock}: {err}")
        if time.monotonic() >= end:
            br.kill()
            br.wait()
            raise TimeoutError(f"bridge did not create {sock} within {deadline_s}s")
        time.sleep(0.03)


def run_single(
    daemon_bin: Path,
    bridge_bin: Path,
    scenario: str,
    mode_key: str,
    seed: int,
    rounds: int,
    window: int,
    commit_delay: int,
) -> dict[str, Any]:
    spec = MODE_SPECS[mode_key]
    with tempfile.TemporaryDirectory(prefix="avid_m2_cmp_") as td:
        tmp = Path(td)
        sock = tmp / "bridge.sock"
        metrics_p = tmp / "metrics.json"
        br = subprocess.Popen(
            [str(bridge_bin), "--socket", str(sock), "--max-clients", "1"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_socket(br, sock)
            cmd = [
                str(daemon_bin),
                "--backend", "sim",
                "--socket", str(sock),
                "--scenario", scenario,
                "--controller-mode", spec["controller_mode"],
                "--controller-model-version", "2",
                "--calibration-mode", "off",
                "--calibration-labels", str(spec["labels"]),
                "--calibration-seed", str(100_000_000 + seed),
                "--calibration-rule", spec["rule"],
                "--rounds", str(rounds),
                "--window", str(window),
                "--seed", str(seed),
                "--commit-delay", str(commit_delay),
                "--metrics-out", str(metrics_p),
            ]
            t0 = time.monotonic()
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=600)
            elapsed = time.monotonic() - t0
            if res.returncode != 0:
                raise RuntimeError(f"{scenario} {mode_key} seed={seed} failed ({res.returncode}): {res.stderr[-400:]}")
            m = json.loads(metrics_p.read_text(encoding="utf-8"))
        finally:
            if br.poll() is None:
                br.kill()
                br.wait()
    cal = m.get("calibration", {})
    return {
        "scenario": scenario,
        "mode_key": mode_key,
        "controller_mode": spec["controller_mode"],
        "calibration_labels": spec["labels"],
        "calibration_rule": spec["rule"],
        "calibration_seed": 100_000_000 + seed,
        "seed": seed,
        "rounds": rounds,
        "window": window,
        "commit_delay": commit_delay,
        "logical_error_rate": float(m["logical_error_rate"]),
        "static_b0_logical_error_rate": float(m["static_b0_logical_error_rate"]),
        "raw_avid_z_failures": int(m["raw_avid_z_failures"]),
        "raw_static_b0_failures": int(m["raw_static_b0_failures"]),
        "used_v2_controller": bool(m.get("used_v2_controller", False)),
        "label_veto_mask": int(cal.get("label_veto_mask", 0)),
        "labels_used": int(cal.get("labels_used", 0)),
        "commit_landed": int(m.get("commit_landed", 0)),
        "commit_starved": int(m.get("commit_starved", 0)),
        "elapsed_s": round(elapsed, 3),
    }


def summarize_records(records: list[dict[str, Any]], scenarios: list[str], mode_keys: list[str]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {
        (r["scenario"], r["mode_key"], r["seed"]): r for r in records
    }
    rows: list[dict[str, Any]] = []
    for sc in scenarios:
        seeds = sorted({r["seed"] for r in records if r["scenario"] == sc})
        static_lers = [by_key[(sc, "static", s)]["logical_error_rate"] if (sc, "static", s) in by_key else by_key[(sc, mode_keys[0], s)]["static_b0_logical_error_rate"] for s in seeds]
        jdp_present = all((sc, "joint_dp_proj", s) in by_key for s in seeds)
        jdp_lers = [by_key[(sc, "joint_dp_proj", s)]["logical_error_rate"] for s in seeds] if jdp_present else []
        for mk in mode_keys:
            lers = [by_key[(sc, mk, s)]["logical_error_rate"] for s in seeds]
            d_st, lo_st, hi_st = paired_bootstrap_ci(lers, static_lers)
            row: dict[str, Any] = {
                "scenario": sc,
                "mode_key": mk,
                "n_seeds": len(seeds),
                "mean_ler_pct": round(float(np.mean(lers)) * 100.0, 4),
                "static_ler_pct": round(float(np.mean(static_lers)) * 100.0, 4),
                "diff_vs_static_pp": round(d_st, 4),
                "ci95_vs_static_lo_pp": round(lo_st, 4),
                "ci95_vs_static_hi_pp": round(hi_st, 4),
                "diff_vs_jdp_pp": "",
                "ci95_vs_jdp_lo_pp": "",
                "ci95_vs_jdp_hi_pp": "",
                "mean_commits_landed": round(float(np.mean([by_key[(sc, mk, s)]["commit_landed"] for s in seeds])), 2),
                "total_starved": sum(by_key[(sc, mk, s)]["commit_starved"] for s in seeds),
            }
            if jdp_present:
                d_j, lo_j, hi_j = paired_bootstrap_ci(lers, jdp_lers)
                row["diff_vs_jdp_pp"] = round(d_j, 4)
                row["ci95_vs_jdp_lo_pp"] = round(lo_j, 4)
                row["ci95_vs_jdp_hi_pp"] = round(hi_j, 4)
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Frozen M2 Principal Matched Decoder Comparison")
    ap.add_argument("--scenarios", default=",".join(DEFAULT_SCENARIOS))
    ap.add_argument("--modes", default="static,joint_dp_proj,avid_r2d2")
    ap.add_argument("--include-calibrated", action="store_true", help="Also run N=256 veto/hybrid_a/hybrid_ab variants")
    ap.add_argument("--seed-start", type=int, default=124815)
    ap.add_argument("--seed-count", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=4096)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--commit-delay", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--daemon", type=Path, default=DEFAULT_DAEMON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--require-native-rtl", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    mode_keys = [m.strip() for m in args.modes.split(",") if m.strip()]
    if args.include_calibrated:
        for extra in (
            "joint_dp_proj+veto256",
            "joint_dp_proj+hybrid_a256",
            "joint_dp_proj+hybrid_ab256",
            "avid_r2d2+veto256",
            "avid_r2d2+hybrid_a256",
            "avid_r2d2+hybrid_ab256",
        ):
            if extra not in mode_keys:
                mode_keys.append(extra)
    for mk in mode_keys:
        if mk not in MODE_SPECS:
            raise ValueError(f"Unknown mode key: {mk}")

    seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
    bridge_bin = resolve_bridge()
    bridge_mode = detect_bridge_mode(bridge_bin)
    if args.require_native_rtl and bridge_mode != "native_verilator_rtl":
        raise RuntimeError(f"--require-native-rtl requested, but bridge mode is {bridge_mode}")

    jobs = [(sc, mk, s) for sc in scenarios for mk in mode_keys for s in seeds]
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "jobs": len(jobs),
            "scenarios": scenarios,
            "modes": mode_keys,
            "seeds": [seeds[0], seeds[-1]],
            "rounds": args.rounds,
            "window": args.window,
            "daemon": str(args.daemon),
            "bridge": str(bridge_bin),
            "bridge_mode": bridge_mode,
        }, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(
                run_single,
                args.daemon,
                bridge_bin,
                sc,
                mk,
                s,
                args.rounds,
                args.window,
                args.commit_delay,
            )
            for sc, mk, s in jobs
        ]
        records = [f.result() for f in futs]
    total_s = time.monotonic() - t_start

    records.sort(key=lambda r: (scenarios.index(r["scenario"]), mode_keys.index(r["mode_key"]), r["seed"]))
    results_path = args.out_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    summary_rows = summarize_records(records, scenarios, mode_keys)
    summary_csv = args.out_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        "# Frozen M2 Principal Matched Decoder Comparison",
        "",
        f"- **Git HEAD:** `{git_rev_parse('HEAD')}` (branch `AVID_EPJ_Patches`)",
        f"- **Original RC Tag:** `AVID_UNIFIED_RC_2026-12-18` (`{git_rev_parse('AVID_UNIFIED_RC_2026-12-18^{commit}')}`)",
        f"- **Simulator Mode:** `{bridge_mode}` (`{bridge_bin.relative_to(REPO_ROOT)}`)",
        f"- **Protocol:** `d=3`, `rounds={args.rounds}`, `window={args.window}`, `commit_delay={args.commit_delay}`, `seeds={seeds[0]}..{seeds[-1]}` (`n={len(seeds)}` per cell, `cal_seed=100000000+seed`)",
        f"- **Total Runs:** `{len(records)}` in `{total_s:.2f}s` (`workers={args.workers}`)",
        f"- **Boundary:** Simulation only (no physical FPGA or live QPU hardware execution).",
        "",
        "| Scenario | Mode | n | Mean LER (%) | Static (%) | Δ vs Static (pp, 95% CI) | Δ vs `joint_dp_proj` (pp, 95% CI) | Starved |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: |",
    ]
    for r in summary_rows:
        st_ci = f"{r['diff_vs_static_pp']:+.3f} [{r['ci95_vs_static_lo_pp']:+.3f}, {r['ci95_vs_static_hi_pp']:+.3f}]"
        if r["diff_vs_jdp_pp"] == "":
            j_ci = "—"
        else:
            j_ci = f"{r['diff_vs_jdp_pp']:+.3f} [{r['ci95_vs_jdp_lo_pp']:+.3f}, {r['ci95_vs_jdp_hi_pp']:+.3f}]"
        md_lines.append(
            f"| `{r['scenario']}` | `{r['mode_key']}` | {r['n_seeds']} | {r['mean_ler_pct']:.3f} | {r['static_ler_pct']:.3f} | {st_ci} | {j_ci} | {r['total_starved']} |"
        )
    summary_md = args.out_dir / "COMPARISON_SUMMARY.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "avid-m2-principal-comparison-v1",
        "git_head": git_rev_parse("HEAD"),
        "rc_tag": "AVID_UNIFIED_RC_2026-12-18",
        "rc_tag_commit": git_rev_parse("AVID_UNIFIED_RC_2026-12-18^{commit}"),
        "bridge_mode": bridge_mode,
        "command": "bash run_scripts/run_m2_principal_comparison.sh",
        "parameters": {
            "scenarios": scenarios,
            "modes": mode_keys,
            "seed_start": args.seed_start,
            "seed_count": args.seed_count,
            "rounds": args.rounds,
            "window": args.window,
            "commit_delay": args.commit_delay,
        },
        "elapsed_seconds": round(total_s, 3),
        "record_count": len(records),
        "binaries": {
            "avid_daemon": {"path": str(args.daemon.relative_to(REPO_ROOT)), "sha256": sha256_file(args.daemon)},
            "avid_cosim_bridge": {"path": str(bridge_bin.relative_to(REPO_ROOT)), "sha256": sha256_file(bridge_bin)},
            "r2d2_v2_checkpoint": {"path": str(DEFAULT_CHECKPOINT.relative_to(REPO_ROOT)), "sha256": sha256_file(DEFAULT_CHECKPOINT)},
        },
        "outputs": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in (results_path, summary_csv, summary_md)
        },
    }
    manifest_p = args.out_dir / "sha256_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[m2-cmp] Wrote {len(records)} records in {total_s:.2f}s -> {args.out_dir}")
    print(f"[m2-cmp] results.jsonl sha256={manifest['outputs']['results.jsonl']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
