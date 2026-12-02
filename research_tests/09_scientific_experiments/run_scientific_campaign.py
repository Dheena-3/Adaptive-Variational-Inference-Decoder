#!/usr/bin/env python3
"""Controlled End-to-End Scientific Campaign (`EXP-01` .. `EXP-08` + Calibration Budget Sweep).

Generates canonical binary syndrome streams via `simulation.stimulus.canonical_stream`,
evaluates strictly matched C0 Static, C1 Adaptive V2, and C2 Calibrated Adaptive V2
configurations over identical byte streams, measures dual-timescale performance with the
compiled C++ `avid_daemon`, and writes raw trial JSONL + statistical summary JSON + plots.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = THIS_DIR.parent
REPO_ROOT = RESEARCH_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

from common.paths import layer_root
from common.stats_utils import (
    clopper_pearson_ci,
    compute_paired_ler_ci_and_tests,
    holm_bonferroni_adjust,
)
from layer3.forward_model.parameter_transition_model import prob_to_logit
from layer3.inference.calibration import (
    CalibrationEngine,
    project_calibrated_candidate_weights,
)
from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
from simulation.stimulus.canonical_stream import (
    export_stimulus_bundle,
    generate_canonical_stimulus,
)
from training.environments.decoder_in_loop import (
    STATIC_LUT_Z,
    count_logical_z_failures,
    decode_window_minsum_osd0_z,
    project_q78_weights_d3,
)
from training.export.export_checkpoint import load_r2d2_checkpoint_bin
from training.models.r2d2_network import ACTION_DEFINITIONS, R2D2Network
from training.observations.observation_builder import ObservationBuilder


def _base_prior_21() -> np.ndarray:
    p0 = np.full(21, 0.004, dtype=np.float64)
    p0[:9] = 0.012
    return p0


def _decode_trial_adaptive(
    net_v2: R2D2Network,
    sx_all: np.ndarray,
    sz_all: np.ndarray,
    err_z_all: np.ndarray,
    epoch_size: int,
    readout_flip_prob: float,
    cal_record: Optional[Any],
    use_v1_isotropic: bool = False,
) -> Dict[str, Any]:
    """Run causal slow-loop posterior/V2 adaptation over matched syndrome array."""
    t0 = time.perf_counter()
    num_rounds = int(len(sx_all))
    est = SequentialPosteriorEstimator(
        temporal_beta=0.55,
        readout_flip_prob=float(readout_flip_prob),
    )
    obs_builder = ObservationBuilder(max_config_age_epochs=16)
    h, c = net_v2.zero_state()

    cal_ok = cal_record is not None and cal_record.status == "success"
    if cal_ok:
        cal_mean = np.clip(np.asarray(cal_record.posterior_mean_21, dtype=np.float64), 1e-4, 0.45)
        est._prev_mean_logit = prob_to_logit(cal_mean)
        est._prev_var_logit = np.full(21, 0.35, dtype=np.float64)
        est._prev_mean_prob = cal_mean.copy()

    total_fails = 0
    action_hist = [0] * len(ACTION_DEFINITIONS)
    prev_action = -1
    last_pkt = None
    prev_sx = None
    prev_sz = None

    for start in range(0, num_rounds, epoch_size):
        end = min(num_rounds, start + epoch_size)
        sx_ep = sx_all[start:end]
        sz_ep = sz_all[start:end]
        ez_ep = err_z_all[start:end]

        if use_v1_isotropic:
            if last_pkt is None:
                corr = STATIC_LUT_Z[sx_ep]
            else:
                pm = last_pkt.posterior_mean_21
                w_q = project_q78_weights_d3(pm[:9], pm[9:], pair_weight_scale=0.0, fallback=False)
                corr = decode_window_minsum_osd0_z(sx_ep, w_q, bp_iterations=3)
            act = 0
        else:
            if start == 0:
                if cal_ok:
                    proj = project_calibrated_candidate_weights(cal_record, pair_weight_scale=1.15)
                    w_q = np.asarray(proj["weights_q78"], dtype=np.int32)
                    corr = decode_window_minsum_osd0_z(sx_ep, w_q, bp_iterations=4)
                    act = 2
                else:
                    corr = STATIC_LUT_Z[sx_ep]
                    act = 0
            else:
                built = obs_builder.build_from_posterior_and_syndromes(
                    posterior_packet=last_pkt.to_layer2_dict(),
                    syndromes_x=prev_sx,
                    syndromes_z=prev_sz,
                )
                step_out = net_v2.step(built["observation_82"], h, c)
                h, c = step_out["h_next"], step_out["c_next"]
                act = int(step_out["action_id"])
                spec = ACTION_DEFINITIONS[act]
                gains = np.clip(1.0 + np.asarray(step_out["qubit_gains"], dtype=np.float64), 0.70, 1.30)
                pm = last_pkt.posterior_mean_21
                p_scale = float(spec["pair_weight_scale"])
                use_fb = bool(spec["fallback"]) or (float(built["observation_82"][80]) > 0.22)
                w_q = project_q78_weights_d3(
                    pm[:9],
                    pm[9:],
                    pair_weight_scale=p_scale,
                    qubit_gains=gains if p_scale > 0.0 else None,
                    fallback=use_fb,
                )
                corr = decode_window_minsum_osd0_z(sx_ep, w_q, bp_iterations=int(spec["bp_iterations"]))
                obs_builder.record_action_update(act != prev_action)
                prev_action = act

        action_hist[act] += 1
        total_fails += count_logical_z_failures(ez_ep, corr)

        # Causal update after decoding this epoch using only syndromes (sx_ep, sz_ep)
        last_pkt = est.step_from_syndrome_windows(sx_ep, sz_ep)
        prev_sx = sx_ep
        prev_sz = sz_ep

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "fails": int(total_fails),
        "shots": num_rounds,
        "ler": float(total_fails) / float(num_rounds),
        "wall_time_ms": float(elapsed_ms),
        "action_hist": action_hist,
    }


def _decode_trial_static(sx_all: np.ndarray, err_z_all: np.ndarray, epoch_size: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    fails = count_logical_z_failures(err_z_all, STATIC_LUT_Z[sx_all])
    return {
        "fails": int(fails),
        "shots": int(len(sx_all)),
        "ler": float(fails) / float(len(sx_all)),
        "wall_time_ms": float((time.perf_counter() - t0) * 1000.0),
    }


def _decode_trial_oracle(bundle: Any, epoch_size: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sx_all = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    err_z_all = np.array([t.err_z_mask for t in bundle.truth], dtype=np.uint16)
    fails = 0
    for start in range(0, len(sx_all), epoch_size):
        end = min(len(sx_all), start + epoch_size)
        tz = np.asarray(bundle.truth[start].true_theta_z_21, dtype=np.float64)
        w_or = project_q78_weights_d3(tz[:9], tz[9:], pair_weight_scale=1.15, fallback=False)
        corr = decode_window_minsum_osd0_z(sx_all[start:end], w_or, bp_iterations=4)
        fails += count_logical_z_failures(err_z_all[start:end], corr)
    return {
        "fails": int(fails),
        "shots": int(len(sx_all)),
        "ler": float(fails) / float(len(sx_all)),
        "wall_time_ms": float((time.perf_counter() - t0) * 1000.0),
    }


def _summarize_arm(arm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    shots = sum(int(r["shot_count"]) for r in arm_rows)
    fails = sum(int(r["logical_failures"]) for r in arm_rows)
    cp = clopper_pearson_ci(fails, shots)
    return {
        "num_trials": len(arm_rows),
        "total_shots": shots,
        "total_logical_failures": fails,
        "ler": cp["rate"],
        "ler_ci95_low": cp["ci95_low"],
        "ler_ci95_high": cp["ci95_high"],
        "mean_wall_time_ms": float(np.mean([r["wall_time_ms"] for r in arm_rows])),
    }


def _run_matched_experiment(
    exp_id: str,
    description: str,
    noise_family: str,
    correlation_strength: float,
    readout_flip_prob: float,
    seeds: Sequence[int],
    num_rounds: int,
    epoch_size: int,
    net_v2: R2D2Network,
    cal_shots_c2: int,
    include_ablation_arms: bool,
    trial_log: List[Dict[str, Any]],
) -> Dict[str, Any]:
    cal_engine = CalibrationEngine(readout_flip_prob=float(readout_flip_prob))
    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {"C0_static": [], "C1_adaptive_v2": [], "C2_calibrated_v2": []}
    if include_ablation_arms:
        rows_by_arm["A1_v1_isotropic"] = []
        rows_by_arm["A4_oracle"] = []

    for s in seeds:
        tid = f"{exp_id}_s{s}"
        bundle = generate_canonical_stimulus(
            trial_id=tid,
            seed=int(s),
            num_rounds=num_rounds,
            noise_family=noise_family,
            correlation_strength=correlation_strength,
            hot_pair_idx=3,
            readout_flip_prob=readout_flip_prob,
            epoch_size=epoch_size,
        )
        stim_sha = hashlib.sha256(bundle.packet_words.tobytes()).hexdigest()
        sx_all = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
        sz_all = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
        ez_all = np.array([t.err_z_mask for t in bundle.truth], dtype=np.uint16)

        # Strictly isolated pre-eval calibration stream matching initial deployment onset
        cal_fam = "stationary" if noise_family in ("gradual_drift", "abrupt_switch", "periodic_drift") else noise_family
        cal_corr = 0.004 if cal_fam == "stationary" else correlation_strength
        cal_bundle = generate_canonical_stimulus(
            trial_id=f"{tid}_cal_isolated",
            seed=int(s) + 900000,
            num_rounds=max(256, cal_shots_c2),
            noise_family=cal_fam,
            correlation_strength=cal_corr,
            hot_pair_idx=3,
            readout_flip_prob=readout_flip_prob,
            epoch_size=epoch_size,
        )
        cal_sx = np.array([e.s_x for e in cal_bundle.events], dtype=np.uint8)
        cal_sz = np.array([e.s_z for e in cal_bundle.events], dtype=np.uint8)
        cal_rec = cal_engine.calibrate(
            cal_sx, cal_sz, [f"{tid}_cal_isolated"], shot_budget=cal_shots_c2, enabled=(cal_shots_c2 > 0)
        )

        res_map = {
            "C0_static": (_decode_trial_static(sx_all, ez_all, epoch_size), 0),
            "C1_adaptive_v2": (_decode_trial_adaptive(net_v2, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, None), 0),
            "C2_calibrated_v2": (_decode_trial_adaptive(net_v2, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, cal_rec), cal_rec.shot_count),
        }
        if include_ablation_arms:
            res_map["A1_v1_isotropic"] = (
                _decode_trial_adaptive(net_v2, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, None, use_v1_isotropic=True),
                0,
            )
            res_map["A4_oracle"] = (_decode_trial_oracle(bundle, epoch_size), 0)

        for arm_name, (r_dict, cshots) in res_map.items():
            rec = {
                "experiment_id": exp_id,
                "arm": arm_name,
                "trial_id": tid,
                "seed": int(s),
                "stimulus_sha256": stim_sha,
                "shot_count": int(r_dict["shots"]),
                "logical_failures": int(r_dict["fails"]),
                "ler": float(r_dict["ler"]),
                "calibration_shots": int(cshots),
                "wall_time_ms": float(r_dict["wall_time_ms"]),
            }
            rows_by_arm[arm_name].append(rec)
            trial_log.append(rec)

    arms_summary = {k: _summarize_arm(v) for k, v in rows_by_arm.items()}
    c0_lers = [r["ler"] for r in rows_by_arm["C0_static"]]
    c1_lers = [r["ler"] for r in rows_by_arm["C1_adaptive_v2"]]
    c2_lers = [r["ler"] for r in rows_by_arm["C2_calibrated_v2"]]
    comparisons = {
        "C1_vs_C0": compute_paired_ler_ci_and_tests(c0_lers, c1_lers),
        "C2_vs_C0": compute_paired_ler_ci_and_tests(c0_lers, c2_lers),
        "C2_vs_C1": compute_paired_ler_ci_and_tests(c1_lers, c2_lers),
    }
    if include_ablation_arms:
        a1_lers = [r["ler"] for r in rows_by_arm["A1_v1_isotropic"]]
        a4_lers = [r["ler"] for r in rows_by_arm["A4_oracle"]]
        comparisons["C2_vs_V1"] = compute_paired_ler_ci_and_tests(a1_lers, c2_lers)
        comparisons["C2_vs_Oracle"] = compute_paired_ler_ci_and_tests(a4_lers, c2_lers)

    return {
        "experiment_id": exp_id,
        "description": description,
        "config": {
            "noise_family": noise_family,
            "correlation_strength": correlation_strength,
            "readout_flip_prob": readout_flip_prob,
            "num_rounds": num_rounds,
            "epoch_size": epoch_size,
            "calibration_shots_c2": cal_shots_c2,
            "seeds": [int(x) for x in seeds],
        },
        "arms": arms_summary,
        "comparisons": comparisons,
    }


def _run_daemon_stress_exp07(repo_root: Path) -> Dict[str, Any]:
    """EXP-07: Live C++ daemon & bridge dual-timescale fast-path/slow-path timing stress."""
    daemon_bin = repo_root / "software" / "build_native" / "avid_daemon"
    bridge_bin = repo_root / "emulator" / "verilator" / "models" / "avid_cosim_bridge"
    if not (daemon_bin.is_file() and bridge_bin.is_file()):
        raise FileNotFoundError("Compiled C++ avid_daemon and avid_cosim_bridge required for EXP-07")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sock = tmp / "exp07.sock"
        b_proc = subprocess.Popen(
            [str(bridge_bin), "--socket", str(sock), "--max-clients", "4"],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for _ in range(100):
                if sock.exists():
                    break
                time.sleep(0.02)

            bundle = generate_canonical_stimulus(
                trial_id="EXP-07_stress",
                seed=70001,
                num_rounds=1536,
                noise_family="hot_pair",
                correlation_strength=0.12,
            )
            stim_bin = Path(export_stimulus_bundle(bundle, tmp / "stim")["bin"])

            out_nom = tmp / "exp07_nominal.json"
            out_burst = tmp / "exp07_burst.json"
            subprocess.run(
                [
                    str(daemon_bin), "--backend", "sim", "--socket", str(sock),
                    "--controller-mode", "avid_r2d2", "--controller-model-version", "2",
                    "--calibration-mode", "on", "--calibration-shots", "256",
                    "--stim-bin", str(stim_bin), "--rounds", "1536", "--seed", "70001",
                    "--metrics-out", str(out_nom),
                ],
                cwd=str(repo_root), check=True, capture_output=True,
            )
            subprocess.run(
                [
                    str(daemon_bin), "--backend", "sim", "--socket", str(sock),
                    "--controller-mode", "avid_r2d2", "--controller-model-version", "2",
                    "--calibration-mode", "on", "--calibration-shots", "256",
                    "--scenario", "burst", "--rounds", "1536", "--seed", "70002",
                    "--metrics-out", str(out_burst),
                ],
                cwd=str(repo_root), check=True, capture_output=True,
            )
            m_nom = json.loads(out_nom.read_text(encoding="utf-8"))
            m_burst = json.loads(out_burst.read_text(encoding="utf-8"))
            return {
                "experiment_id": "EXP-07",
                "description": "Dual-timescale fast-path non-blocking under slow calibration and burst stress",
                "nominal_stream": {
                    "used_v2_controller": m_nom["used_v2_controller"],
                    "observation_dimension": m_nom["observation_dimension"],
                    "bp_core_cycles_mean": m_nom["bp_core_cycles_mean"],
                    "bp_core_cycles_max": m_nom["bp_core_cycles_max"],
                    "mean_estimator_us": m_nom["mean_estimator_us"],
                    "slow_loop_cpu_utilization_10ms_pct": m_nom["slow_loop_cpu_utilization_10ms_pct"],
                    "commit_request_count": m_nom["commit_audit"]["commit_request_count"],
                    "commit_ack_count": m_nom["commit_audit"]["commit_ack_count"],
                    "calibration_shots": m_nom["calibration"]["shot_count"],
                    "epoch_commit_reconciled": m_nom["epoch_commit_reconciled"],
                },
                "burst_stress": {
                    "used_v2_controller": m_burst["used_v2_controller"],
                    "bp_core_cycles_mean": m_burst["bp_core_cycles_mean"],
                    "bp_core_cycles_max": m_burst["bp_core_cycles_max"],
                    "fast_burst_subepoch_adaptations": m_burst["fast_burst_subepoch_adaptations"],
                    "slow_loop_cpu_utilization_10ms_pct": m_burst["slow_loop_cpu_utilization_10ms_pct"],
                    "hal_rejected_transactions": m_burst["hal_rejected_transactions"],
                    "epoch_commit_reconciled": m_burst["epoch_commit_reconciled"],
                },
            }
        finally:
            b_proc.terminate()
            try:
                b_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                b_proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AVID controlled publication scientific campaign.")
    parser.add_argument("--out-json", type=Path, default=RESEARCH_ROOT / "results" / "json" / "scientific_campaign_summary.json")
    parser.add_argument("--out-jsonl", type=Path, default=RESEARCH_ROOT / "results" / "jsonl" / "scientific_campaign_trials.jsonl")
    parser.add_argument("--fig-dir", type=Path, default=RESEARCH_ROOT / "results" / "figures")
    args = parser.parse_args()

    l2_root = layer_root("layer2")
    ckpt_bin = l2_root / "checkpoints" / "v2" / "r2d2_v2_trained.bin"
    ckpt_sha = hashlib.sha256(ckpt_bin.read_bytes()).hexdigest()
    net_v2, _ = load_r2d2_checkpoint_bin(ckpt_bin, expected_version=2)

    trial_log: List[Dict[str, Any]] = []
    experiments: Dict[str, Any] = {}

    # EXP-01: Stationary Baseline (n=12 paired seeds x 1024 rounds)
    experiments["EXP-01"] = _run_matched_experiment(
        "EXP-01",
        "Stationary baseline comparison (verify adaptation/calibration stability)",
        "stationary", 0.004, 0.001, list(range(101, 113)), 1024, 256, net_v2, 256, False, trial_log,
    )

    # EXP-02: Non-Stationary Regime Drift (n=16 paired seeds x 2048 rounds = 8 epochs)
    experiments["EXP-02"] = _run_matched_experiment(
        "EXP-02",
        "Non-stationary hot-pair drift across C0 Static, C1 Adaptive V2, C2 Calibrated V2",
        "gradual_drift", 0.16, 0.002, list(range(201, 217)), 2048, 256, net_v2, 256, False, trial_log,
    )

    # EXP-03: Spatially Correlated Hot-Pair Sweep
    corr_sweep = {}
    for c_val in (0.04, 0.08, 0.12, 0.16):
        sub_id = f"EXP-03_corr_{int(round(c_val * 100)):02d}"
        corr_sweep[f"{c_val:.2f}"] = _run_matched_experiment(
            sub_id, f"Hot-pair correlation strength {c_val:.2f}",
            "hot_pair", c_val, 0.002, list(range(301, 313)), 1024, 256, net_v2, 256, False, trial_log,
        )
    experiments["EXP-03"] = {
        "experiment_id": "EXP-03",
        "description": "Spatially correlated hot-pair sweep (rho in {0.04, 0.08, 0.12, 0.16})",
        "sweep": corr_sweep,
        "comparisons": {"C2_vs_C0": corr_sweep["0.12"]["comparisons"]["C2_vs_C0"]},
    }

    # EXP-04: Readout Noise Dominance
    experiments["EXP-04"] = _run_matched_experiment(
        "EXP-04",
        "Noisy readout resilience vs static LUT baseline",
        "noisy_readout", 0.12, 0.015, list(range(401, 413)), 1024, 256, net_v2, 256, False, trial_log,
    )

    # EXP-05: Calibration Budget Sweep (0, 64, 128, 256, 512, 1024 shots)
    budget_sweep: Dict[str, Any] = {}
    for shots_b in (0, 64, 128, 256, 512, 1024):
        sub = _run_matched_experiment(
            f"EXP-05_shots_{shots_b}",
            f"Calibration shot budget sweep: shots={shots_b}",
            "hot_pair", 0.14, 0.002, list(range(501, 513)), 1024, 256, net_v2, shots_b, False, trial_log,
        )
        budget_sweep[str(shots_b)] = {
            "shot_budget": shots_b,
            "c2_calibrated_arm": sub["arms"]["C2_calibrated_v2"],
            "c0_static_arm": sub["arms"]["C0_static"],
            "c2_vs_c0": sub["comparisons"]["C2_vs_C0"],
        }
    experiments["EXP-05"] = {
        "experiment_id": "EXP-05",
        "description": "Calibration budget sweep across 0, 64, 128, 256, 512, 1024 shots",
        "budget_sweep": budget_sweep,
        "comparisons": {"C2_vs_C0": budget_sweep["256"]["c2_vs_c0"]},
    }

    # EXP-06: Component Ablation Study
    experiments["EXP-06"] = _run_matched_experiment(
        "EXP-06",
        "Component ablation: C0 Static vs V1 Isotropic vs V2 Uncalibrated vs V2 Calibrated vs Oracle",
        "hot_pair", 0.14, 0.002, list(range(601, 617)), 1024, 256, net_v2, 256, True, trial_log,
    )

    # EXP-07: Dual-Timescale Live C++ Daemon + Bridge Stress
    experiments["EXP-07"] = _run_daemon_stress_exp07(REPO_ROOT)

    # EXP-08: Robustness & Stale/Isolated Calibration Guard Verification
    abrupt_res = _run_matched_experiment(
        "EXP-08",
        "Abrupt mid-trial noise regime switch + isolation & staleness guards",
        "abrupt_switch", 0.16, 0.002, list(range(801, 813)), 1536, 256, net_v2, 256, False, trial_log,
    )
    cal_eng = CalibrationEngine(
        readout_flip_prob=0.002,
        forbidden_train_trial_ids={"train_secret"},
        forbidden_eval_trial_ids={"eval_secret"},
    )
    b_probe = generate_canonical_stimulus("probe", 888, num_rounds=256, noise_family="hot_pair")
    sx_p = np.array([e.s_x for e in b_probe.events], dtype=np.uint8)
    sz_p = np.array([e.s_z for e in b_probe.events], dtype=np.uint8)
    rej_eval = cal_eng.calibrate(sx_p, sz_p, ["eval_secret"], shot_budget=256, enabled=True)
    ok_cal = cal_eng.calibrate(sx_p, sz_p, ["cal_clean"], shot_budget=256, enabled=True, epoch_id=0)
    stale_proj = project_calibrated_candidate_weights(ok_cal, current_epoch=32, max_staleness_epochs=8)
    abrupt_res["guard_verification"] = {
        "eval_leakage_rejected": rej_eval.status == "rejected",
        "stale_projection_rejected": not bool(stale_proj["accepted"]),
        "stale_fallback_reason": stale_proj["reason"],
    }
    experiments["EXP-08"] = abrupt_res

    # Apply Holm-Bonferroni correction across the primary adaptive benefit p-values
    holm_keys = ["EXP-02", "EXP-03", "EXP-04", "EXP-06", "EXP-08"]
    raw_p = [float(experiments[k]["comparisons"]["C2_vs_C0"]["p_value_wilcoxon"]) for k in holm_keys]
    adj_p = holm_bonferroni_adjust(raw_p)
    for k, ap in zip(holm_keys, adj_p):
        experiments[k]["comparisons"]["C2_vs_C0"]["p_holm_adjusted"] = float(ap)

    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_sha = "unknown"

    summary = {
        "provenance": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_sha,
            "v2_checkpoint_sha256": ckpt_sha,
            "hostname": platform.node(),
            "python_version": platform.python_version(),
        },
        "experiments": experiments,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for row in trial_log:
            fh.write(json.dumps(row) + "\n")

    # Generate publication summary figures directly from measured campaign results
    budgets = [0, 64, 128, 256, 512, 1024]
    lers_b = [budget_sweep[str(b)]["c2_calibrated_arm"]["ler"] for b in budgets]
    lo_b = [ler - budget_sweep[str(b)]["c2_calibrated_arm"]["ler_ci95_low"] for b, ler in zip(budgets, lers_b)]
    hi_b = [budget_sweep[str(b)]["c2_calibrated_arm"]["ler_ci95_high"] - ler for b, ler in zip(budgets, lers_b)]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.errorbar(budgets, lers_b, yerr=[lo_b, hi_b], marker="o", linewidth=2, capsize=4, label="C2 Calibrated Adaptive V2")
    ax.axhline(budget_sweep["0"]["c0_static_arm"]["ler"], linestyle="--", color="gray", label="C0 Static LUT")
    ax.set_xlabel("Calibration Shot Budget")
    ax.set_ylabel("Logical Error Rate (Z_L, 95% Clopper-Pearson CI)")
    ax.set_title("EXP-05: Held-Out Hot-Pair LER vs Calibration Budget")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.fig_dir / "fig_campaign_calibration_budget.png", dpi=180)
    plt.close(fig)

    corrs = ["0.04", "0.08", "0.12", "0.16"]
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.0))
    for arm, lbl, mrk in (("C0_static", "C0 Static", "s"), ("C1_adaptive_v2", "C1 Adaptive V2", "^"), ("C2_calibrated_v2", "C2 Calibrated V2", "o")):
        ax2.plot([float(c) for c in corrs], [corr_sweep[c]["arms"][arm]["ler"] for c in corrs], marker=mrk, linewidth=2, label=lbl)
    ax2.set_xlabel("Spatial Hot-Pair Correlation Strength")
    ax2.set_ylabel("Logical Error Rate (Z_L)")
    ax2.set_title("EXP-03: LER Across Spatially Correlated Hot-Pair Regimes")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(args.fig_dir / "fig_campaign_spatial_correlation.png", dpi=180)
    plt.close(fig2)

    print(f"[campaign] Wrote {args.out_json} and {len(trial_log)} trial rows to {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
