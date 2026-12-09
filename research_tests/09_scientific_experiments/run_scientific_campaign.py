#!/usr/bin/env python3
"""Controlled End-to-End Scientific Campaign (`EXP-01` .. `EXP-11` + Calibration Sweep).

Reads frozen `research_tests/configs/experiment_matrix.yaml`, enforces real Git/checkpoint/config
provenance via `common.provenance`, generates canonical binary stimuli once per trajectory,
logs immutable raw trial records (`results/raw/scientific_campaign_trials.jsonl`) with full
consumed-input hashes, executes isolated live C++/Verilator-bridge stress (`EXP-07`),
and invokes the read-only `statistical_analysis.analyse_campaign` pipeline.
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
import yaml

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = THIS_DIR.parent
REPO_ROOT = RESEARCH_ROOT.parent
for p in (str(REPO_ROOT), str(RESEARCH_ROOT), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.paths import layer_root
from common.provenance import (
    collect_git_provenance,
    collect_toolchain_versions,
    create_experiment_manifest,
    sha256_canonical_json,
    sha256_file,
)
from common.stats_utils import (
    clopper_pearson_ci,
    compute_paired_ler_ci_and_tests,
    holm_bonferroni_adjust,
)
from common.stimulus_integrity import build_arm_consumption_record
from layer3.forward_model.parameter_transition_model import prob_to_logit
from layer3.inference.calibration import (
    CalibrationEngine,
    project_calibrated_candidate_weights,
)
from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
from simulation.stimulus.canonical_stream import (
    GENERATOR_VERSION,
    export_stimulus_bundle,
    generate_canonical_stimulus,
)
from statistical_analysis.analyse_campaign import run_analysis
from training.environments.decoder_in_loop import (
    STATIC_LUT_Z,
    count_logical_z_failures,
    decode_window_minsum_osd0_z,
    project_q78_weights_d3,
)
from training.export.export_checkpoint import load_r2d2_checkpoint_bin
from training.models.r2d2_network import ACTION_DEFINITIONS, R2D2Network
from training.observations.observation_builder import ObservationBuilder

ZERO_CKPT_SHA = "0" * 64


def _base_prior_21() -> np.ndarray:
    p0 = np.full(21, 0.004, dtype=np.float64)
    p0[:9] = 0.012
    return p0


def _decode_trial_adaptive(
    net_v2: R2D2Network,
    bundle: Any,
    sx_all: np.ndarray,
    sz_all: np.ndarray,
    err_z_all: np.ndarray,
    epoch_size: int,
    readout_flip_prob: float,
    cal_record: Optional[Any],
    use_v1_isotropic: bool = False,
    collect_epochs: bool = False,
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
    adaptation_count = 0
    commit_count = 0
    last_pkt = None
    prev_sx = None
    prev_sz = None
    rmse_vals: List[float] = []
    epoch_records: List[Dict[str, Any]] = []
    prev_w_q: Optional[np.ndarray] = None

    for start in range(0, num_rounds, epoch_size):
        end = min(num_rounds, start + epoch_size)
        sx_ep = sx_all[start:end]
        sz_ep = sz_all[start:end]
        ez_ep = err_z_all[start:end]
        true_tz = np.asarray(bundle.truth[start].true_theta_z_21, dtype=np.float64)

        if use_v1_isotropic:
            if last_pkt is None:
                corr = STATIC_LUT_Z[sx_ep]
            else:
                pm = last_pkt.posterior_mean_21
                w_q = project_q78_weights_d3(pm[:9], pm[9:], pair_weight_scale=0.0, fallback=False)
                corr = decode_window_minsum_osd0_z(sx_ep, w_q, bp_iterations=3)
                commit_count += 1
            act = 0
        else:
            if start == 0:
                if cal_ok:
                    proj = project_calibrated_candidate_weights(cal_record, pair_weight_scale=1.15)
                    w_q = np.asarray(proj["weights_q78"], dtype=np.int32)
                    corr = decode_window_minsum_osd0_z(sx_ep, w_q, bp_iterations=4)
                    act = 2
                    commit_count += 1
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
                if act != prev_action:
                    adaptation_count += 1
                commit_count += 1
                obs_builder.record_action_update(act != prev_action)
                prev_action = act
                rmse_vals.append(float(np.sqrt(np.mean((pm - true_tz) ** 2))))

        action_hist[act] += 1
        ep_fails = count_logical_z_failures(ez_ep, corr)
        total_fails += ep_fails

        # Strictly causal posterior update after completing epoch
        last_pkt = est.step_from_syndrome_windows(sx_ep, sz_ep)
        prev_sx = sx_ep
        prev_sz = sz_ep
        if collect_epochs:
            cur_w = None if ((use_v1_isotropic and start == 0) or (not use_v1_isotropic and start == 0 and not cal_ok)) else w_q
            w_delta = 0.0 if (prev_w_q is None or cur_w is None) else float(np.linalg.norm(cur_w.astype(np.float64) - prev_w_q.astype(np.float64)))
            if cur_w is not None:
                prev_w_q = np.asarray(cur_w, dtype=np.int32).copy()
            epoch_records.append({
                "epoch_idx": int(start // epoch_size),
                "shots": int(end - start),
                "fails": int(ep_fails),
                "ler": float(ep_fails) / float(max(1, end - start)),
                "action_id": int(act),
                "weight_l2_delta": w_delta,
                "posterior_mean_21": last_pkt.posterior_mean_21.tolist(),
                "posterior_var_21": last_pkt.posterior_var_21.tolist(),
                "ppc_tvd": float(last_pkt.estimator_residual_tvd),
                "true_theta_z_21": true_tz.tolist(),
            })

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out: Dict[str, Any] = {
        "fails": int(total_fails),
        "shots": num_rounds,
        "ler": float(total_fails) / float(num_rounds),
        "wall_time_ms": float(elapsed_ms),
        "adaptation_count": int(adaptation_count),
        "commit_count": int(commit_count),
        "estimator_rmse": float(np.mean(rmse_vals)) if rmse_vals else 0.0,
        "action_hist": action_hist,
    }
    if collect_epochs:
        out["epochs"] = epoch_records
    return out


def _decode_trial_static(sx_all: np.ndarray, err_z_all: np.ndarray) -> Dict[str, Any]:
    t0 = time.perf_counter()
    fails = count_logical_z_failures(err_z_all, STATIC_LUT_Z[sx_all])
    return {
        "fails": int(fails),
        "shots": int(len(sx_all)),
        "ler": float(fails) / float(len(sx_all)),
        "wall_time_ms": float((time.perf_counter() - t0) * 1000.0),
        "adaptation_count": 0,
        "commit_count": 0,
        "estimator_rmse": 0.0,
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
        "adaptation_count": 0,
        "commit_count": int(len(sx_all) // epoch_size),
        "estimator_rmse": 0.0,
    }


def _summarize_arm(arm_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    shots = sum(int(r["shot_count"]) for r in arm_rows)
    fails = sum(int(r["logical_failures"]) for r in arm_rows)
    cp = clopper_pearson_ci(fails, shots)
    return {
        "independent_units": len(arm_rows),
        "num_trials": len(arm_rows),
        "total_shots": shots,
        "total_logical_failures": fails,
        "ler": cp["rate"],
        "ler_ci95_low": cp["ci95_low"],
        "ler_ci95_high": cp["ci95_high"],
        "pooled_ci_note": "descriptive_shot_level_binomial_assuming_independence",
        "mean_wall_time_ms": float(np.mean([r["wall_time_ms"] for r in arm_rows])),
        "mean_adaptation_count": float(np.mean([r["adaptation_count"] for r in arm_rows])),
        "mean_commit_count": float(np.mean([r["commit_count"] for r in arm_rows])),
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
    ckpt_v2_sha: str,
    cfg_sha: str,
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
        traj_id = f"{exp_id}_traj_{s}"
        bundle = generate_canonical_stimulus(
            trial_id=traj_id,
            seed=int(s),
            num_rounds=num_rounds,
            noise_family=noise_family,
            correlation_strength=correlation_strength,
            hot_pair_idx=3,
            readout_flip_prob=readout_flip_prob,
            epoch_size=epoch_size,
        )
        stim_sha = bundle.binary_sha256
        event_ids = [ev.event_id for ev in bundle.events]
        sx_all = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
        sz_all = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
        ez_all = np.array([t.err_z_mask for t in bundle.truth], dtype=np.uint16)

        # Strictly isolated pre-eval calibration stream matching initial deployment onset
        cal_fam = "stationary" if noise_family in ("gradual_drift", "abrupt_switch", "periodic_drift") else noise_family
        cal_corr = 0.004 if cal_fam == "stationary" else correlation_strength
        cal_bundle = generate_canonical_stimulus(
            trial_id=f"{traj_id}_cal_isolated",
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
            cal_sx, cal_sz, [f"{traj_id}_cal_isolated"], shot_budget=cal_shots_c2, enabled=(cal_shots_c2 > 0)
        )

        res_map = {
            "C0_static": (_decode_trial_static(sx_all, ez_all), 0, 0.0, ZERO_CKPT_SHA),
            "C1_adaptive_v2": (_decode_trial_adaptive(net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, None), 0, 0.0, ckpt_v2_sha),
            "C2_calibrated_v2": (
                _decode_trial_adaptive(net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, cal_rec),
                cal_rec.shot_count,
                float(cal_rec.elapsed_time * 1000.0),
                ckpt_v2_sha,
            ),
        }
        if include_ablation_arms:
            res_map["A1_v1_isotropic"] = (
                _decode_trial_adaptive(net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, None, use_v1_isotropic=True),
                0,
                0.0,
                ckpt_v2_sha,
            )
            res_map["A4_oracle"] = (_decode_trial_oracle(bundle, epoch_size), 0, 0.0, ZERO_CKPT_SHA)

        for arm_name, (r_dict, cshots, cal_ms, arm_ckpt) in res_map.items():
            cons = build_arm_consumption_record(
                experiment_id=exp_id,
                trajectory_id=traj_id,
                trial_id=f"{traj_id}_{arm_name}",
                arm=arm_name,
                stimulus_sha256=stim_sha,
                consumed_event_ids=event_ids,
                checkpoint_sha256=arm_ckpt,
                configuration_sha256=cfg_sha,
            )
            rec = {
                **cons,
                "seed": int(s),
                "shot_count": int(r_dict["shots"]),
                "logical_failures": int(r_dict["fails"]),
                "ler": float(r_dict["ler"]),
                "calibration_shots": int(cshots),
                "calibration_elapsed_ms": float(cal_ms),
                "adaptation_count": int(r_dict["adaptation_count"]),
                "commit_count": int(r_dict["commit_count"]),
                "estimator_rmse": float(r_dict["estimator_rmse"]),
                "wall_time_ms": float(r_dict["wall_time_ms"]),
            }
            rows_by_arm[arm_name].append(rec)
            trial_log.append(rec)

    arms_summary = {k: _summarize_arm(v) for k, v in rows_by_arm.items()}
    c0_lers = [r["ler"] for r in rows_by_arm["C0_static"]]
    c1_lers = [r["ler"] for r in rows_by_arm["C1_adaptive_v2"]]
    c2_lers = [r["ler"] for r in rows_by_arm["C2_calibrated_v2"]]
    comparisons = {
        "C1_vs_C0": compute_paired_ler_ci_and_tests(c0_lers, c1_lers, seed=2026),
        "C2_vs_C0": compute_paired_ler_ci_and_tests(c0_lers, c2_lers, seed=2026),
        "C2_vs_C1": compute_paired_ler_ci_and_tests(c1_lers, c2_lers, seed=2026),
    }
    if include_ablation_arms:
        a1_lers = [r["ler"] for r in rows_by_arm["A1_v1_isotropic"]]
        a4_lers = [r["ler"] for r in rows_by_arm["A4_oracle"]]
        comparisons["C2_vs_V1"] = compute_paired_ler_ci_and_tests(a1_lers, c2_lers, seed=2026)
        comparisons["C2_vs_Oracle"] = compute_paired_ler_ci_and_tests(a4_lers, c2_lers, seed=2026)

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


def _run_isolated_bridge_daemon_case(
    daemon_bin: Path,
    bridge_bin: Path,
    repo_root: Path,
    tag: str,
    daemon_args: Sequence[str],
) -> Dict[str, Any]:
    """Launch a fresh isolated Verilator/co-sim bridge + C++ daemon pair and reconcile traces."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sock = Path(f"/tmp/avid_exp07_{os.getpid()}_{tag}.sock")
        sock.unlink(missing_ok=True)
        b_metrics = tmp / f"{tag}_bridge_metrics.json"
        b_txlog = tmp / f"{tag}_bridge_tx.jsonl"
        d_metrics = tmp / f"{tag}_daemon_metrics.json"
        d_trace = tmp / f"{tag}_daemon_trace.jsonl"

        b_proc = subprocess.Popen(
            [
                str(bridge_bin),
                "--socket", str(sock),
                "--tx-log", str(b_txlog),
                "--metrics-out", str(b_metrics),
                "--max-clients", "2",
            ],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for _ in range(100):
                if sock.exists():
                    break
                time.sleep(0.02)
            if not sock.exists():
                raise RuntimeError(f"EXP-07 {tag}: bridge socket failed to initialize")

            extra_paths = {}
            resolved_args: List[str] = []
            for a in daemon_args:
                if a == "{STIM_BIN}":
                    bundle = generate_canonical_stimulus(
                        trial_id=f"EXP07_{tag}", seed=70001, num_rounds=int(daemon_args[daemon_args.index("--rounds") + 1]),
                        noise_family="hot_pair", correlation_strength=0.12,
                    )
                    stim_bin = export_stimulus_bundle(bundle, tmp / "stim")["bin"]
                    extra_paths["stimulus_sha256"] = bundle.binary_sha256
                    resolved_args.append(str(stim_bin))
                else:
                    resolved_args.append(a)

            cmd = [
                str(daemon_bin),
                "--backend", "sim",
                "--socket", str(sock),
                *resolved_args,
                "--metrics-out", str(d_metrics),
                "--trace-out", str(d_trace),
            ]
            subprocess.run(cmd, cwd=str(repo_root), check=True, capture_output=True)
        finally:
            b_proc.terminate()
            try:
                b_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                b_proc.kill()
            sock.unlink(missing_ok=True)

        dm = json.loads(d_metrics.read_text(encoding="utf-8"))
        bm = json.loads(b_metrics.read_text(encoding="utf-8"))
        traces = [json.loads(ln) for ln in d_trace.read_text(encoding="utf-8").splitlines() if ln.strip()]
        commit_cycles = [int(t["commit_cycles"]) for t in traces if t.get("commit_acked")]
        req_ids = [t["request_id"] for t in traces if t.get("commit_requested")]

        return {
            "used_v2_controller": dm["used_v2_controller"],
            "observation_dimension": dm["observation_dimension"],
            "checkpoint_fingerprint": dm["r2d2_checkpoint_fingerprint"],
            "bp_core_cycles_mean": dm["bp_core_cycles_mean"],
            "bp_core_cycles_min": dm["bp_core_cycles_min"],
            "bp_core_cycles_max": dm["bp_core_cycles_max"],
            "axis_total_cycles_mean": dm["axis_total_cycles_mean"],
            "mean_estimator_us": dm["mean_estimator_us"],
            "max_estimator_us": dm["max_estimator_us"],
            "slow_loop_cpu_utilization_10ms_pct": dm["slow_loop_cpu_utilization_10ms_pct"],
            "commit_request_count": dm["commit_audit"]["commit_request_count"],
            "commit_ack_count": dm["commit_audit"]["commit_ack_count"],
            "weight_bank_commits": dm["weight_bank_commits"],
            "bridge_final_epoch_count": bm["final_epoch_count"],
            "bridge_rejected_transactions": bm["rejected_transactions"],
            "hal_rejected_transactions": dm["hal_rejected_transactions"],
            "fast_burst_subepoch_adaptations": dm["fast_burst_subepoch_adaptations"],
            "calibration_shots": dm["calibration"]["shot_count"],
            "epoch_commit_reconciled": dm["epoch_commit_reconciled"],
            "trace_request_ids": req_ids,
            "commit_cycles_p50": float(np.percentile(commit_cycles, 50)) if commit_cycles else 0.0,
            "commit_cycles_p95": float(np.percentile(commit_cycles, 95)) if commit_cycles else 0.0,
            "commit_cycles_max": max(commit_cycles) if commit_cycles else 0,
            "dropped_events": int(dm["validator_invalid_flags"]) + int(dm["validator_seq_gaps"]),
        }


def _run_daemon_stress_exp07(repo_root: Path, num_rounds: int = 4096) -> Dict[str, Any]:
    """EXP-07: Isolated live C++ daemon & bridge dual-timescale timing and reconciliation."""
    daemon_bin = repo_root / "software" / "build_native" / "avid_daemon"
    bridge_bin = repo_root / "emulator" / "verilator" / "models" / "avid_cosim_bridge"
    if not (daemon_bin.is_file() and bridge_bin.is_file()):
        raise FileNotFoundError("Compiled C++ avid_daemon and avid_cosim_bridge required for EXP-07")

    rounds_str = str(int(num_rounds))
    nom = _run_isolated_bridge_daemon_case(
        daemon_bin, bridge_bin, repo_root, "nominal",
        [
            "--controller-mode", "avid_r2d2",
            "--controller-model-version", "2",
            "--calibration-mode", "on",
            "--calibration-shots", "256",
            "--stim-bin", "{STIM_BIN}",
            "--rounds", rounds_str,
            "--seed", "70001",
        ],
    )
    burst = _run_isolated_bridge_daemon_case(
        daemon_bin, bridge_bin, repo_root, "burst",
        [
            "--controller-mode", "avid_r2d2",
            "--controller-model-version", "2",
            "--calibration-mode", "on",
            "--calibration-shots", "256",
            "--scenario", "burst",
            "--rounds", rounds_str,
            "--seed", "70002",
        ],
    )
    return {
        "experiment_id": "EXP-07",
        "description": "Dual-timescale fast-path non-blocking and full commit reconciliation under isolated nominal and burst stress",
        "nominal_stream": nom,
        "burst_stress": burst,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AVID controlled publication scientific campaign.")
    parser.add_argument("--config", type=Path, default=RESEARCH_ROOT / "configs" / "experiment_matrix.yaml")
    parser.add_argument("--raw-out", type=Path, default=RESEARCH_ROOT / "results" / "raw" / "scientific_campaign_trials.jsonl")
    parser.add_argument("--out-json", type=Path, default=RESEARCH_ROOT / "results" / "json" / "scientific_campaign_summary.json")
    parser.add_argument("--out-jsonl", type=Path, default=RESEARCH_ROOT / "results" / "jsonl" / "scientific_campaign_trials.jsonl")
    parser.add_argument("--manifests-dir", type=Path, default=RESEARCH_ROOT / "results" / "raw" / "experiment_manifests")
    parser.add_argument("--final-manifest", type=Path, default=RESEARCH_ROOT / "results" / "manifests" / "final_run_manifest.json")
    parser.add_argument("--fig-dir", type=Path, default=RESEARCH_ROOT / "results" / "figures")
    parser.add_argument("--require-clean", action="store_true", help="Fail if working tree is dirty")
    args = parser.parse_args()

    matrix_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg_sha = sha256_canonical_json(matrix_cfg)
    git_prov = collect_git_provenance(repo_root=REPO_ROOT, require_clean=bool(args.require_clean))
    tools_info = collect_toolchain_versions()

    l2_root = layer_root("layer2")
    ckpt_bin = l2_root / "checkpoints" / "v2" / "r2d2_v2_trained.bin"
    ckpt_sha = sha256_file(ckpt_bin)
    net_v2, _ = load_r2d2_checkpoint_bin(ckpt_bin, expected_version=2)

    run_id = f"avid_campaign_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{git_prov['git_commit'][:8]}"
    args.manifests_dir.mkdir(parents=True, exist_ok=True)
    args.final_manifest.parent.mkdir(parents=True, exist_ok=True)

    trial_log: List[Dict[str, Any]] = []
    experiments: Dict[str, Any] = {}
    exp_defs = matrix_cfg["experiments"]

    def _emit_manifest(eid: str, params: Dict[str, Any], seed_val: int, tcount: int) -> None:
        m = create_experiment_manifest(
            experiment_id=eid,
            run_id=run_id,
            random_seed=seed_val,
            experiment_parameters=params,
            trial_count=tcount,
            checkpoint_path=ckpt_bin,
            resolved_config=matrix_cfg,
            stimulus_generator_version=GENERATOR_VERSION,
            simulator_version=tools_info["verilator_version"],
            repo_root=REPO_ROOT,
            require_clean_git=bool(args.require_clean),
        )
        (args.manifests_dir / f"{eid}_manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

    # EXP-01..EXP-04, EXP-05, EXP-06, EXP-07, EXP-08, EXP-09, EXP-10, EXP-11
    for eid in ("EXP-01", "EXP-02", "EXP-04", "EXP-06", "EXP-08", "EXP-09", "EXP-10", "EXP-11"):
        spec = exp_defs[eid]
        seeds = list(range(int(spec["seed_start"]), int(spec["seed_start"]) + int(spec["num_trajectories"])))
        prev_len = len(trial_log)
        experiments[eid] = _run_matched_experiment(
            eid, spec["purpose"], spec["noise_family"], float(spec["correlation_strength"]),
            float(spec["readout_flip_prob"]), seeds, int(spec["num_rounds"]), int(spec["epoch_size"]),
            net_v2, ckpt_sha, cfg_sha, int(spec["calibration_shots_c2"]),
            include_ablation_arms=(eid == "EXP-06"), trial_log=trial_log,
        )
        if eid == "EXP-08":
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
            experiments[eid]["guard_verification"] = {
                "eval_leakage_rejected": rej_eval.status == "rejected",
                "stale_projection_rejected": not bool(stale_proj["accepted"]),
                "stale_fallback_reason": stale_proj["reason"],
            }
        _emit_manifest(eid, spec, int(spec["seed_start"]), len(trial_log) - prev_len)

    # EXP-03 sweep
    s03 = exp_defs["EXP-03"]
    seeds03 = list(range(int(s03["seed_start"]), int(s03["seed_start"]) + int(s03["num_trajectories"])))
    corr_sweep = {}
    prev_len = len(trial_log)
    for c_val in s03["correlation_strengths"]:
        sub_id = f"EXP-03_corr_{int(round(float(c_val) * 100)):02d}"
        corr_sweep[f"{float(c_val):.2f}"] = _run_matched_experiment(
            sub_id, f"Hot-pair correlation strength {float(c_val):.2f}",
            s03["noise_family"], float(c_val), float(s03["readout_flip_prob"]), seeds03,
            int(s03["num_rounds"]), int(s03["epoch_size"]), net_v2, ckpt_sha, cfg_sha,
            int(s03["calibration_shots_c2"]), False, trial_log,
        )
    experiments["EXP-03"] = {
        "experiment_id": "EXP-03",
        "description": "Spatially correlated hot-pair sweep (rho in {0.04, 0.08, 0.12, 0.16})",
        "sweep": corr_sweep,
        "comparisons": {"C2_vs_C0": corr_sweep["0.12"]["comparisons"]["C2_vs_C0"]},
    }
    _emit_manifest("EXP-03", s03, int(s03["seed_start"]), len(trial_log) - prev_len)

    # EXP-05 calibration budget sweep
    s05 = exp_defs["EXP-05"]
    seeds05 = list(range(int(s05["seed_start"]), int(s05["seed_start"]) + int(s05["num_trajectories"])))
    budget_sweep: Dict[str, Any] = {}
    prev_len = len(trial_log)
    for shots_b in s05["budgets"]:
        sub = _run_matched_experiment(
            f"EXP-05_shots_{shots_b}",
            f"Calibration shot budget sweep: shots={shots_b}",
            s05["noise_family"], float(s05["correlation_strength"]), float(s05["readout_flip_prob"]),
            seeds05, int(s05["num_rounds"]), int(s05["epoch_size"]), net_v2, ckpt_sha, cfg_sha,
            int(shots_b), False, trial_log,
        )
        budget_sweep[str(shots_b)] = {
            "shot_budget": int(shots_b),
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
    _emit_manifest("EXP-05", s05, int(s05["seed_start"]), len(trial_log) - prev_len)

    # EXP-07 Live C++ + Verilator Bridge Stress
    exp07_rounds = int(exp_defs["EXP-07"].get("num_rounds", 4096))
    experiments["EXP-07"] = _run_daemon_stress_exp07(REPO_ROOT, num_rounds=exp07_rounds)
    _emit_manifest("EXP-07", exp_defs["EXP-07"], 70001, 2)

    # Family-wise Holm-Bonferroni over primary confirmatory family ONLY
    holm_keys = ["EXP-02", "EXP-03", "EXP-04", "EXP-06", "EXP-08", "EXP-11"]
    raw_p = [float(experiments[k]["comparisons"]["C2_vs_C0"]["p_value_wilcoxon"]) for k in holm_keys]
    adj_p = holm_bonferroni_adjust(raw_p, family_name="primary_adaptation")
    for k, ap in zip(holm_keys, adj_p):
        experiments[k]["comparisons"]["C2_vs_C0"]["p_holm_adjusted"] = float(ap)

    # Persist immutable raw records + compatible paths
    args.raw_out.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    raw_text = "\n".join(json.dumps(row) for row in trial_log) + "\n"
    args.raw_out.write_text(raw_text, encoding="utf-8")
    args.out_jsonl.write_text(raw_text, encoding="utf-8")

    # Run independent read-only statistical analyzer over archived raw trials
    analysis_meta = run_analysis(
        input_jsonl=args.raw_out,
        output_dir=RESEARCH_ROOT / "results" / "processed",
        reports_dir=RESEARCH_ROOT / "results" / "reports",
        tables_dir=RESEARCH_ROOT / "results" / "tables",
        figures_dir=args.fig_dir,
        n_resamples=10000,
        bootstrap_seed=2026,
    )

    corrs = ["0.04", "0.08", "0.12", "0.16"]
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.0))
    for arm, lbl, mrk in (
        ("C0_static", "C0 Static", "s"),
        ("C1_adaptive_v2", "C1 Adaptive V2", "^"),
        ("C2_calibrated_v2", "C2 Calibrated V2", "o"),
    ):
        ax2.plot([float(c) for c in corrs], [corr_sweep[c]["arms"][arm]["ler"] for c in corrs], marker=mrk, linewidth=2, label=lbl)
    ax2.set_xlabel("Spatial Hot-Pair Correlation Strength")
    ax2.set_ylabel("Logical Error Rate (Z_L)")
    ax2.set_title("EXP-03: LER Across Spatially Correlated Hot-Pair Regimes")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(args.fig_dir / "fig_campaign_spatial_correlation.png", dpi=180)
    plt.close(fig2)

    final_manifest = create_experiment_manifest(
        experiment_id="ALL_CAMPAIGN_EXP01_TO_EXP11",
        run_id=run_id,
        random_seed=2026,
        experiment_parameters={"matrix_config": str(args.config.relative_to(REPO_ROOT)), "experiments": sorted(experiments.keys())},
        trial_count=len(trial_log),
        checkpoint_path=ckpt_bin,
        resolved_config=matrix_cfg,
        stimulus_generator_version=GENERATOR_VERSION,
        simulator_version=tools_info["verilator_version"],
        repo_root=REPO_ROOT,
        require_clean_git=bool(args.require_clean),
    )
    final_manifest["v2_checkpoint_sha256"] = ckpt_sha
    final_manifest["raw_trials_sha256"] = sha256_file(args.raw_out)
    final_manifest["analysis_summary"] = analysis_meta
    args.final_manifest.write_text(json.dumps(final_manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "provenance": {
            **git_prov,
            **tools_info,
            "run_id": run_id,
            "timestamp_utc": final_manifest["created_at_utc"],
            "v2_checkpoint_sha256": ckpt_sha,
            "configuration_sha256": cfg_sha,
            "raw_trials_sha256": final_manifest["raw_trials_sha256"],
        },
        "experiments": experiments,
    }
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"[campaign] Wrote {args.out_json} and {len(trial_log)} matched trial rows under Git SHA {git_prov['git_commit'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
