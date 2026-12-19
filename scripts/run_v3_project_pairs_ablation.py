#!/usr/bin/env python3
"""V3 Estimator-Only Projection Ablation Runner (Mode B vs Mode D, 180 Paired Trials).

Protocol (AVID_Estimator_and_V3_Fixes.pdf, p. 1):
  - Mode D: joint_dp_proj with --project-pairs true (default)
  - Mode B: joint_dp_proj with --no-project-pairs (same MAP fits, base weights, safety FSM & commits)
  - 6 scenarios x 30 seeds (124815..124844) x 2 modes = 360 daemon invocations (180 paired trials)
  - d = 3, W = 256, 4,096 scored rounds, no labels, zero commit delay
  - 5,000x paired bootstrap 95% percentile CI on (D - B) in percentage points (negative = projection helped)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DAEMON = REPO_ROOT / "software" / "build_native" / "avid_daemon"
BRIDGE = REPO_ROOT / "emulator" / "bridge" / "build" / "avid_cosim_bridge"

SCENARIOS = [
    ("correlated_noise", "Hot pair"),
    ("heldout_multi_pair_12_67", "Held-out pairs"),
    ("alias_single_hot_matched", "Matched single"),
    ("heldout_alias_single_08", "Held-out single"),
    ("slowly_drifting_noise", "Slow drift"),
    ("stationary_noise", "Stationary"),
]
SEEDS = list(range(124815, 124845))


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
            err = (br.stderr.read() if br.stderr else "").strip()
            raise TimeoutError(f"bridge did not create {sock} within {deadline_s}s: {err}")
        time.sleep(0.05)


def _run_one(scenario: str, seed: int, project_pairs: bool, diag_out: Path | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="avid_v3_pp_") as td:
        tmp = Path(td)
        sock = tmp / "bridge.sock"
        metrics_p = tmp / "metrics.json"
        br = subprocess.Popen(
            [str(BRIDGE), "--socket", str(sock)],
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_socket(br, sock)
            cmd = [
                str(DAEMON),
                "--backend", "sim",
                "--socket", str(sock),
                "--scenario", scenario,
                "--controller-mode", "joint_dp_proj",
                "--rounds", "4096",
                "--window", "256",
                "--seed", str(seed),
                "--commit-delay", "0",
                "--metrics-out", str(metrics_p),
            ]
            if not project_pairs:
                cmd.append("--no-project-pairs")
            if diag_out is not None:
                cmd += ["--diag-window-out", str(diag_out)]
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=600)
            if res.returncode != 0:
                raise RuntimeError(f"{scenario} s={seed} pp={project_pairs} failed: {res.stderr[-400:]}")
            d = json.loads(metrics_p.read_text(encoding="utf-8"))
        finally:
            if br.poll() is None:
                br.kill()
                br.wait()
            if sock.exists():
                os.remove(sock)
    return {
        "scenario": scenario,
        "seed": seed,
        "project_pairs": bool(d["project_pairs"]),
        "pair_projection_edits": int(d["pair_projection_edits"]),
        "weight_bank_commits": int(d["weight_bank_commits"]),
        "decoded_rounds": int(d["decoded_rtl_transactions"]),
        "avid_failures": int(d["raw_avid_z_failures"]),
        "static_failures": int(d["raw_static_b0_failures"]),
        "ler_pct": 100.0 * int(d["raw_avid_z_failures"]) / max(1, int(d["decoded_rtl_transactions"])),
        "static_ler_pct": 100.0 * int(d["raw_static_b0_failures"]) / max(1, int(d["decoded_rtl_transactions"])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports/v3_evidence_report/data")
    ap.add_argument("--fig-out", type=Path, default=REPO_ROOT / "reports/v3_evidence_report/figures/fig_v3_project_pairs_ablation.png")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Single-stream replay parity gate (correlated_noise, seed 124815)
    with tempfile.TemporaryDirectory(prefix="avid_v3_gate_") as td:
        tmp = Path(td)
        diag_d_p = tmp / "diag_d.jsonl"
        diag_b_p = tmp / "diag_b.jsonl"
        gd = _run_one("correlated_noise", 124815, True, diag_d_p)
        gb = _run_one("correlated_noise", 124815, False, diag_b_p)
        diag_d = [json.loads(ln) for ln in diag_d_p.read_text().splitlines() if ln.strip()]
        diag_b = [json.loads(ln) for ln in diag_b_p.read_text().splitlines() if ln.strip()]
        assert gd["pair_projection_edits"] > 0 and gb["pair_projection_edits"] == 0
        assert gb["weight_bank_commits"] > 1
        max_theta_diff = max(abs(a - b) for rd, rb in zip(diag_d, diag_b) for a, b in zip(rd["theta_z"], rb["theta_z"]))
        base_match = all(rd["base_q78_z"] == rb["base_q78_z"] for rd, rb in zip(diag_d, diag_b))
        b_eq_final = all(rb["base_q78_z"] == rb["final_q78_z"] for rb in diag_b)
        assert max_theta_diff <= 1e-7 and base_match and b_eq_final
        gate_path = args.out_dir / "project_pairs_replay_gate.jsonl"
        with gate_path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"gate": "mode_d", **gd, "windows": len(diag_d), "max_theta_diff": max_theta_diff, "base_match": base_match}) + "\n")
            fh.write(json.dumps({"gate": "mode_b", **gb, "windows": len(diag_b), "b_base_eq_final": b_eq_final}) + "\n")
        print(f"[GATE PASS] D edits={gd['pair_projection_edits']} B edits={gb['pair_projection_edits']} max_dtheta={max_theta_diff:.2e} base_match={base_match}")

    # 2. Run 180 paired trials (360 daemon runs)
    tasks = [(sc, s, pp) for sc, _ in SCENARIOS for s in SEEDS for pp in (False, True)]
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda x: _run_one(*x), tasks))
    print(f"Completed {len(results)} daemon runs ({len(results)//2} paired trials) in {time.monotonic() - t0:.1f}s")

    # Index and save paired seed CSV
    by_key = {(r["scenario"], r["seed"], r["project_pairs"]): r for r in results}
    seed_csv = args.out_dir / "project_pairs_180trials.csv"
    with seed_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "scenario", "seed", "decoded_rounds", "static_ler_pct",
            "mode_b_ler_pct", "mode_d_ler_pct", "d_minus_b_pp",
            "mode_b_edits", "mode_d_edits", "mode_b_commits", "mode_d_commits",
        ])
        for sc, _ in SCENARIOS:
            for s in SEEDS:
                rb = by_key[(sc, s, False)]
                rd = by_key[(sc, s, True)]
                w.writerow([
                    sc, s, rd["decoded_rounds"], f"{rd['static_ler_pct']:.6f}",
                    f"{rb['ler_pct']:.6f}", f"{rd['ler_pct']:.6f}", f"{rd['ler_pct'] - rb['ler_pct']:+.6f}",
                    rb["pair_projection_edits"], rd["pair_projection_edits"],
                    rb["weight_bank_commits"], rd["weight_bank_commits"],
                ])

    # 3. 5,000x paired bootstrap 95% percentile CI on (D - B) pp
    rng = np.random.default_rng(2026)
    summary_rows = []
    for sc, label in SCENARIOS:
        b_arr = np.array([by_key[(sc, s, False)]["ler_pct"] for s in SEEDS], dtype=np.float64)
        d_arr = np.array([by_key[(sc, s, True)]["ler_pct"] for s in SEEDS], dtype=np.float64)
        st_arr = np.array([by_key[(sc, s, True)]["static_ler_pct"] for s in SEEDS], dtype=np.float64)
        diffs = d_arr - b_arr
        idx = rng.integers(0, len(SEEDS), size=(5000, len(SEEDS)))
        boot = diffs[idx].mean(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        summary_rows.append({
            "scenario": sc,
            "label": label,
            "seeds": len(SEEDS),
            "static_ler_pct": float(st_arr.mean()),
            "mode_b_ler_pct": float(b_arr.mean()),
            "mode_d_ler_pct": float(d_arr.mean()),
            "d_minus_b_pp": float(diffs.mean()),
            "ci95_lo_pp": lo,
            "ci95_hi_pp": hi,
            "mode_b_edits_mean": float(np.mean([by_key[(sc, s, False)]["pair_projection_edits"] for s in SEEDS])),
            "mode_d_edits_mean": float(np.mean([by_key[(sc, s, True)]["pair_projection_edits"] for s in SEEDS])),
            "mode_b_commits_mean": float(np.mean([by_key[(sc, s, False)]["weight_bank_commits"] for s in SEEDS])),
            "mode_d_commits_mean": float(np.mean([by_key[(sc, s, True)]["weight_bank_commits"] for s in SEEDS])),
        })

    sum_csv = args.out_dir / "project_pairs_summary_6rows.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    # 4. Generate academic-serif comparison figure
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_v3_pp")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
        "font.size": 8.5, "axes.edgecolor": "#444444", "axes.linewidth": 0.7,
        "grid.color": "#dddddd", "grid.linewidth": 0.5,
    })
    labels = [r["label"] for r in summary_rows]
    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.3), dpi=240)
    w_bar = 0.26
    ax1.bar(x - w_bar, [r["static_ler_pct"] for r in summary_rows], w_bar, color="#666666", label="Static")
    ax1.bar(x, [r["mode_b_ler_pct"] for r in summary_rows], w_bar, color="#1f5f99", label="Mode B (no proj.)")
    ax1.bar(x + w_bar, [r["mode_d_ler_pct"] for r in summary_rows], w_bar, color="#9c3b14", label="Mode D (proj. on)")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=7.2)
    ax1.set_ylabel("Mean LER (%)"); ax1.set_title("Mean LER: Static vs Mode B vs Mode D")
    ax1.grid(True, axis="y"); ax1.legend(fontsize=6.8, frameon=True, facecolor="white")

    ys = np.array([r["d_minus_b_pp"] for r in summary_rows])
    lo_e = ys - np.array([r["ci95_lo_pp"] for r in summary_rows])
    hi_e = np.array([r["ci95_hi_pp"] for r in summary_rows]) - ys
    ax2.errorbar(x, ys, yerr=[lo_e, hi_e], fmt="o", color="#222222", capsize=3.5, lw=1.2)
    ax2.axhline(0.0, color="#9c3b14", ls="--", lw=0.9)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=7.2)
    ax2.set_ylabel("D − B (percentage points)"); ax2.set_title("Paired Effect of Pair Projection (5,000× CI)")
    ax2.grid(True, axis="y")
    fig.tight_layout()
    args.fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig_out)
    plt.close(fig)
    print(f"Wrote {seed_csv}, {sum_csv}, and {args.fig_out}")
    for r in summary_rows:
        print(f"  {r['label']:16s}: B={r['mode_b_ler_pct']:.3f}% D={r['mode_d_ler_pct']:.3f}% D-B={r['d_minus_b_pp']:+.3f} [{r['ci95_lo_pp']:+.3f}, {r['ci95_hi_pp']:+.3f}] pp  edits={r['mode_b_edits_mean']:.1f}/{r['mode_d_edits_mean']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
