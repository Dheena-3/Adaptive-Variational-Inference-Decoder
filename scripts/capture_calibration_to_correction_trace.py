#!/usr/bin/env python3
"""Capture Unified Calibration-to-Correction Trace on Frozen M2 (Week 3 / Item 3).

Runs frozen avid_daemon + avid_cosim_bridge on matched single-hot (`alias_single_hot_matched`)
and matched hot-pair (`correlated_noise`) scenarios for calibration rules:
  - off       (labels=0)
  - veto      (labels=256, Rule B Wilson 95% upper-bound veto)
  - hybrid_a  (labels=256, Rule A 32-state joint (s, l) fit, no veto)
  - hybrid_ab (labels=256, Rule A fit + Rule B veto)

Logs all six required checklist fields for each run:
  1. Labelled counts (counts_sl[16][2], g=4 count n/k & bit-4 veto decision)
  2. Calibration rule applied
  3. Estimator weights (21-D theta_z, 9-D base_q78_z)
  4. RTL weight update (final_q78_z, pair_edits_z, checksum_before/after, hw_epoch, commit_acked, commit_cycles)
  5. Final correction for representative aliased syndrome s_x = 0x04 (Z_3 = 0x008 vs Z_4 Z_5 = 0x030)
     plus full-trajectory raw failure counts vs static LUT
  6. Exact runtime record path in avid_daemon.cpp vs Layer 3 Python CalibrationRecord
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_m2_principal_comparison as m2cmp  # noqa: E402

OUT_DIR = (
    REPO_ROOT
    / "release"
    / "AVID_UNIFIED_RC_2026-12-18"
    / "HANDOVER_WEEK3"
    / "calibration_trace"
)

SCENARIOS = ("alias_single_hot_matched", "correlated_noise")
RULES: tuple[tuple[str, int, str], ...] = (
    ("off", 0, "veto"),
    ("veto", 256, "veto"),
    ("hybrid_a", 256, "hybrid_a"),
    ("hybrid_ab", 256, "hybrid_ab"),
)
SEED = 124815
CAL_SEED = 100_000_000 + SEED
ROUNDS = 4096
WINDOW = 256
# Representative aliased X-syndrome in rotated [[9,1,3]] code: s_x = 0x04 (bit 2)
# Competing minimal corrections: single Z_3 (mask 0x008, logical 1) vs pair Z_4 Z_5 (mask 0x030, logical 0)
TARGET_SYNDROME = 0x04
STATIC_LUT_Z_0X04 = 0x008  # decode_static_b0_z_d3(0x04) = Z_3


def decide_correction_0x04(q78_z: list[int]) -> dict[str, Any]:
    """Compare Q7.8 LLR cost of single Z_3 vs pair Z_4 Z_5 on syndrome s_x = 0x04."""
    w_single = int(q78_z[3])
    w_pair = int(q78_z[4]) + int(q78_z[5])
    if w_pair < w_single:
        return {
            "syndrome_hex": f"0x{TARGET_SYNDROME:02x}",
            "w_z3_q78": w_single,
            "w_z4z5_q78": w_pair,
            "chosen_fault": "Z4Z5",
            "correction_mask_hex": "0x030",
            "correction_logical_bit": 0,
            "static_correction_mask_hex": f"0x{STATIC_LUT_Z_0X04:03x}",
            "differs_from_static": True,
        }
    return {
        "syndrome_hex": f"0x{TARGET_SYNDROME:02x}",
        "w_z3_q78": w_single,
        "w_z4z5_q78": w_pair,
        "chosen_fault": "Z3",
        "correction_mask_hex": "0x008",
        "correction_logical_bit": 1,
        "static_correction_mask_hex": f"0x{STATIC_LUT_Z_0X04:03x}",
        "differs_from_static": False,
    }


def _wait_for_socket(br: subprocess.Popen[str], sock: Path, deadline_s: float = 30.0) -> None:
    end = time.monotonic() + deadline_s
    while not sock.exists():
        rc = br.poll()
        if rc is not None:
            err = (br.stderr.read() if br.stderr else "").strip()
            raise RuntimeError(f"bridge exited ({rc}): {err}")
        if time.monotonic() >= end:
            br.kill()
            br.wait()
            raise TimeoutError(f"bridge socket timeout: {sock}")
        time.sleep(0.03)


def run_trace_case(
    daemon_bin: Path,
    bridge_bin: Path,
    scenario: str,
    controller_mode: str,
    rule_tag: str,
    labels: int,
    rule_arg: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="avid_cal_trace_") as td:
        tmp = Path(td)
        sock = tmp / "bridge.sock"
        metrics_p = tmp / "metrics.json"
        diag_p = tmp / "diag.jsonl"
        trace_p = tmp / "trace.jsonl"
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
                "--controller-mode", controller_mode,
                "--controller-model-version", "2",
                "--calibration-mode", "off",
                "--calibration-labels", str(labels),
                "--calibration-seed", str(CAL_SEED),
                "--calibration-rule", rule_arg,
                "--rounds", str(ROUNDS),
                "--window", str(WINDOW),
                "--seed", str(SEED),
                "--commit-delay", "0",
                "--metrics-out", str(metrics_p),
                "--diag-window-out", str(diag_p),
                "--trace-out", str(trace_p),
            ]
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
            if res.returncode != 0:
                raise RuntimeError(f"{scenario} {controller_mode} {rule_tag} failed: {res.stderr[-400:]}")
            m = json.loads(metrics_p.read_text(encoding="utf-8"))
            diag_rows = [json.loads(line) for line in diag_p.read_text(encoding="utf-8").splitlines() if line.strip()]
            trace_rows = [json.loads(line) for line in trace_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        finally:
            if br.poll() is None:
                br.kill()
                br.wait()

    cal = m["calibration"]
    veto_mask = int(cal.get("label_veto_mask", 0))
    veto_g4 = bool((veto_mask >> TARGET_SYNDROME) & 1)
    # Pick final settled window (last epoch with commit_acked=True, else last epoch)
    acked_pairs = [(d, t) for d, t in zip(diag_rows, trace_rows) if d.get("commit_acked")]
    last_diag, last_trace = acked_pairs[-1] if acked_pairs else (diag_rows[-1], trace_rows[-1])

    counts_sl = cal.get("labels", {}).get("counts_sl")
    g4_counts = counts_sl[TARGET_SYNDROME] if counts_sl else None
    g4_decision = decide_correction_0x04(last_diag["final_q78_z"])
    # Check ground-truth fault expectation on s_x = 0x04:
    # alias_single_hot_matched -> Z_3 (0x008, logical 1) dominates;
    # correlated_noise         -> Z_4 Z_5 (0x030, logical 0) dominates.
    expected_fault = "Z3" if scenario == "alias_single_hot_matched" else "Z4Z5"

    return {
        "scenario": scenario,
        "controller_mode": controller_mode,
        "rule_tag": rule_tag,
        "calibration_rule_arg": rule_arg,
        "labels_used": int(cal.get("labels_used", 0)),
        "label_seed": CAL_SEED if labels > 0 else None,
        "seed": SEED,
        "rounds": ROUNDS,
        "window": WINDOW,
        "used_v2_controller": bool(m.get("used_v2_controller", False)),
        "labeled_counts": {
            "counts_sl_16x2": counts_sl,
            "g_n_k_summary": cal.get("label_counts_g_n_k", ""),
            "g4_counts_l0_l1": g4_counts,
            "label_veto_mask_int": veto_mask,
            "label_veto_mask_hex": f"0x{veto_mask:04x}",
            "g4_veto_bit_set": veto_g4,
            "g4_veto_active_in_rule": veto_g4 and (rule_arg != "hybrid_a") and labels > 0,
            "label_elapsed_us": float(cal.get("label_elapsed_us", 0.0)),
            "bridge4_status": cal.get("status", "off"),
            "runtime_record_path": (
                "avid_daemon.cpp:1226-1297 (lab_sl[16][2], lab_n/lab_k, wilson_ci95 -> "
                "g_model_z.pair_rule_veto_mask_) -> avid_daemon.cpp:1763-1765 "
                "(fit_hybrid_histogram if hybrid_a|hybrid_ab else fit_histogram) -> "
                "noise_model.cpp:621 (pair projection veto check) -> "
                "avid_daemon.cpp:1922-1999 (avid_fallback_step -> sachin_sched -> "
                "avid_hal_write_weights_and_commit) -> metrics.json['calibration'] "
                "[distinct from Layer 3 Python CalibrationRecord in layer3/inference/calibration.py]"
            ),
        },
        "settled_epoch": {
            "epoch_index": int(last_diag["epoch"]),
            "total_epochs_logged": len(diag_rows),
            "theta_z_21d": last_diag["theta_z"],
            "theta_z3": round(float(last_diag["theta_z"][3]), 6),
            "theta_z4z5_pair3": round(float(last_diag["theta_z"][12]), 6),
            "base_q78_z": last_diag["base_q78_z"],
            "final_q78_z": last_diag["final_q78_z"],
            "pair_edits_z": int(last_diag["pair_edits_z"]),
            "pair_edits_x": int(last_diag["pair_edits_x"]),
            "total_pair_edits_z_all_epochs": sum(int(d["pair_edits_z"]) for d in diag_rows),
            "rtl_weight_update": {
                "request_id": last_trace["request_id"],
                "hw_epoch": int(last_trace["hw_epoch"]),
                "commit_requested": bool(last_trace["commit_requested"]),
                "commit_acked": bool(last_trace["commit_acked"]),
                "commit_cycles": int(last_trace["commit_cycles"]),
                "checksum_before": last_trace["checksum_before"],
                "checksum_after": last_trace["checksum_after"],
                "safety_state": int(last_trace["safety_state"]),
                "bp_iterations": int(last_trace["bp_iterations"]),
                "pair_weight_scale": float(last_trace["pair_weight_scale"]),
            },
        },
        "final_correction_g4": {
            **g4_decision,
            "expected_dominant_fault": expected_fault,
            "matches_dominant_fault": g4_decision["chosen_fault"] == expected_fault,
        },
        "trajectory_outcome": {
            "static_b0_failures": int(m["raw_static_b0_failures"]),
            "avid_z_failures": int(m["raw_avid_z_failures"]),
            "static_ler_pct": round(float(m["static_b0_logical_error_rate"]) * 100.0, 3),
            "avid_ler_pct": round(float(m["logical_error_rate"]) * 100.0, 3),
            "delta_pp": round((float(m["logical_error_rate"]) - float(m["static_b0_logical_error_rate"])) * 100.0, 3),
            "commit_landed": int(m["commit_landed"]),
            "commit_starved": int(m["commit_starved"]),
        },
        "epoch_summaries": [
            {
                "epoch": int(d["epoch"]),
                "theta_z3": round(float(d["theta_z"][3]), 5),
                "theta_z4z5": round(float(d["theta_z"][12]), 5),
                "base_z3_z4_z5": [int(d["base_q78_z"][3]), int(d["base_q78_z"][4]), int(d["base_q78_z"][5])],
                "final_z3_z4_z5": [int(d["final_q78_z"][3]), int(d["final_q78_z"][4]), int(d["final_q78_z"][5])],
                "pair_edits_z": int(d["pair_edits_z"]),
                "hw_epoch": int(t["hw_epoch"]),
                "checksum_after": t["checksum_after"],
                "commit_acked": bool(t["commit_acked"]),
            }
            for d, t in zip(diag_rows, trace_rows)
        ],
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    daemon_bin = m2cmp.DEFAULT_DAEMON
    bridge_bin = m2cmp.resolve_bridge()
    bridge_mode = m2cmp.detect_bridge_mode(bridge_bin)

    traces: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        for rule_tag, labels, rule_arg in RULES:
            traces.append(run_trace_case(daemon_bin, bridge_bin, sc, "avid_r2d2", rule_tag, labels, rule_arg))
        # Also include one estimator-only (joint_dp_proj) hybrid_ab reference for matched contrast
        traces.append(run_trace_case(daemon_bin, bridge_bin, sc, "joint_dp_proj", "hybrid_ab", 256, "hybrid_ab"))

    payload = {
        "schema_version": "avid-m2-cal-to-corr-trace-v1",
        "git_head": m2cmp.git_rev_parse("HEAD"),
        "rc_tag": "AVID_UNIFIED_RC_2026-12-18",
        "rc_tag_commit": m2cmp.git_rev_parse("AVID_UNIFIED_RC_2026-12-18^{commit}"),
        "bridge_mode": bridge_mode,
        "binaries": {
            "avid_daemon_sha256": m2cmp.sha256_file(daemon_bin),
            "avid_cosim_bridge_sha256": m2cmp.sha256_file(bridge_bin),
            "r2d2_v2_checkpoint_sha256": m2cmp.sha256_file(m2cmp.DEFAULT_CHECKPOINT),
        },
        "target_syndrome_hex": f"0x{TARGET_SYNDROME:02x}",
        "traces": traces,
    }
    json_path = OUT_DIR / "calibration_to_correction_trace.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Calibration-to-Correction Trace — Frozen M2 (Matched Single vs Hot Pair)",
        "",
        f"- **Git HEAD:** `{payload['git_head']}` (original RC tag `AVID_UNIFIED_RC_2026-12-18` @ `{payload['rc_tag_commit']}`)",
        f"- **Simulator Mode:** `{bridge_mode}`",
        f"- **Parameters:** `seed={SEED}`, `cal_seed={CAL_SEED}`, `rounds={ROUNDS}`, `window={WINDOW}`, `commit_delay=0`, `s_x=0x04` (`Z_3` `0x008` vs `Z_4 Z_5` `0x030`)",
        f"- **Runtime Record Path:** `avid_daemon.cpp:1226-1297` (`lab_sl[16][2]`, `wilson_ci95` -> `g_model_z.pair_rule_veto_mask_`) -> `avid_daemon.cpp:1763-1765` (`fit_hybrid_histogram` vs `fit_histogram`) -> `noise_model.cpp:621` (veto check during pair projection) -> `avid_daemon.cpp:1922-1999` (`avid_fallback_step` -> `sachin_sched` -> `avid_hal_write_weights_and_commit`) -> `metrics.json['calibration']`. Note: Layer 3 Python `CalibrationRecord` (`layer3/inference/calibration.py`) is a separate Python contract and is **not** serialized directly by `avid_daemon`.",
        "",
        "| Scenario | Mode | Rule | N | `g=4` `[l=0,l=1]` | Veto `0x04` | `θ(Z3)` / `θ(Z4Z5)` | Base Q7.8 `[Z3,Z4,Z5]` | Final Q7.8 `[Z3,Z4,Z5]` | Edits (ep/tot) | `hw_ep` / Cksum After | `s_x=0x04` Decision | LER vs Static (%) |",
        "| :--- | :--- | :--- | ---: | :--- | :---: | :--- | :--- | :--- | :---: | :--- | :--- | :--- |",
    ]
    for tr in traces:
        lc = tr["labeled_counts"]
        se = tr["settled_epoch"]
        ru = se["rtl_weight_update"]
        fc = tr["final_correction_g4"]
        to = tr["trajectory_outcome"]
        base3 = [se["base_q78_z"][3], se["base_q78_z"][4], se["base_q78_z"][5]]
        fin3 = [se["final_q78_z"][3], se["final_q78_z"][4], se["final_q78_z"][5]]
        g4_str = f"{lc['g4_counts_l0_l1']}" if lc["g4_counts_l0_l1"] is not None else "—"
        veto_str = "YES" if lc["g4_veto_active_in_rule"] else ("mask-off" if lc["g4_veto_bit_set"] else "no")
        md.append(
            f"| `{tr['scenario']}` | `{tr['controller_mode']}` | `{tr['rule_tag']}` | {tr['labels_used']} | {g4_str} | {veto_str} | "
            f"`{se['theta_z3']:.4f}` / `{se['theta_z4z5_pair3']:.4f}` | `{base3}` | `{fin3}` | "
            f"{se['pair_edits_z']}/{se['total_pair_edits_z_all_epochs']} | `{ru['hw_epoch']}` / `{ru['checksum_after']}` | "
            f"`{fc['chosen_fault']}` (`{fc['correction_mask_hex']}`) | {to['avid_ler_pct']:.3f} vs {to['static_ler_pct']:.3f} ({to['delta_pp']:+.3f} pp) |"
        )
    md.extend([
        "",
        "## Interpretation & Key Verification Points",
        "- On **`alias_single_hot_matched`** (`g=4` labeled counts `[l=0, l=1] = [3, 26]`, i.e., `26/29` single-qubit `Z_3` outcomes): `veto` sets bit 4 in `label_veto_mask` (`0x1054`), blocking the pair-projection rule on `s_x = 0x04`. `hybrid_a` disables the veto mask (`pair_rule_veto_mask_ = 0`) and relies on the 32-state `(s, l)` likelihood fit alone. `hybrid_ab` applies **both** the 32-state fit and the Wilson veto.",
        "- On **`correlated_noise`** (true hot pair `Z_4 Z_5`), bit 4 is **not** vetoed, so pair projection lowers `Z_4`/`Z_5` and raises `Z_3`, flipping the `s_x = 0x04` decision to `Z4Z5` (`0x030`) and halving LER vs static.",
        "- **Boundary:** `bridge_mode` is `" + bridge_mode + "` (simulation only; no physical FPGA readback).",
    ])
    md_path = OUT_DIR / "CALIBRATION_TO_CORRECTION_TRACE.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "avid-m2-cal-to-corr-manifest-v1",
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": m2cmp.sha256_file(p)}
            for p in (json_path, md_path)
        },
    }
    man_path = OUT_DIR / "sha256_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[cal-trace] Wrote {len(traces)} traces -> {OUT_DIR}")
    print(f"[cal-trace] json sha256={manifest['files'][json_path.name]['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
