#!/usr/bin/env python3
"""Part 1: Longer-Duration Multi-Scenario Dataset Collector for AVID-DQ.

Generates a deterministic, zero-leakage syndrome-to-correction dataset across four
intended noise scenarios (`stationary`, `correlated`, `burst`, `drifting`) with
strict trajectory-level `train`/`val`/`test` partitioning, physical file separation
between ordinary inference inputs and simulator ground truth, 82-D Layer-2
observation features, 21-D Layer-3 estimator snapshots, optional compiled C++ +
Verilator RTL execution, and full SHA-256 manifests.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulation.reference.code_model.css_code_builder import RotatedSurfaceCode, build_rotated_d3_code
from simulation.reference.noise_model.joint_dp_likelihood import CorrelatedNoiseModel
from simulation.reference.noise_model.logical_class_distribution import LogicalClassDistributionEngine
from simulation.stimulus.canonical_stream import (
    _regime_theta_at_round,
    export_stimulus_bundle,
    generate_canonical_stimulus,
    strip_truth_for_decoder,
)
from training.observations.observation_builder import ObservationBuilder

DATASET_VERSION = "avid-dq-v1.0.0"
COLLECTOR_GIT_CMD = ["git", "rev-parse", "HEAD"]


@dataclass(frozen=True)
class TrajectorySpec:
    trajectory_id: str
    noise_scenario: str          # High-level WP2 family: stationary|correlated|burst|drifting
    generator_family: str        # canonical_stream family
    partition: str               # train|val|test (strictly trajectory-disjoint)
    seed: int
    num_rounds: int
    correlation_strength: float
    hot_pair_idx: int
    readout_flip_prob: float
    dropout_prob: float
    window_rounds: int = 256
    calibration_per_epoch: int = 32


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_revision(repo_root: Path) -> str:
    try:
        return subprocess.check_output(COLLECTOR_GIT_CMD, cwd=str(repo_root), text=True).strip()
    except Exception:
        return "unknown"


def build_default_trajectory_plan(num_rounds: int = 4096) -> List[TrajectorySpec]:
    """Construct 48 independent trajectories (12 per scenario; 24 train / 8 val / 16 test)."""
    plan: List[TrajectorySpec] = []

    def _split(idx: int) -> str:
        if idx < 6:
            return "train"
        if idx < 8:
            return "val"
        return "test"

    # Scenario A: Stationary (12 trajectories)
    for i in range(12):
        plan.append(
            TrajectorySpec(
                trajectory_id=f"T_STAT_{i:02d}",
                noise_scenario="stationary",
                generator_family="stationary",
                partition=_split(i),
                seed=10000 + i,
                num_rounds=num_rounds,
                correlation_strength=0.004,
                hot_pair_idx=3,
                readout_flip_prob=0.002,
                dropout_prob=0.015 if (i % 3 == 0) else 0.005,
            )
        )

    # Scenario B: Correlated (8 hot_pair in train/val + 4 heldout_pair_12_67 in test)
    for i in range(12):
        part = _split(i)
        gen = "heldout_pair_12_67" if part == "test" else "hot_pair"
        plan.append(
            TrajectorySpec(
                trajectory_id=f"T_CORR_{i:02d}",
                noise_scenario="correlated",
                generator_family=gen,
                partition=part,
                seed=10100 + i,
                num_rounds=num_rounds,
                correlation_strength=0.080 + 0.004 * (i % 4),
                hot_pair_idx=(3 + (i % 3)) % 12,
                readout_flip_prob=0.002,
                dropout_prob=0.015 if (i % 3 == 0) else 0.005,
            )
        )

    # Scenario C: Burst (12 abrupt_switch trajectories)
    for i in range(12):
        plan.append(
            TrajectorySpec(
                trajectory_id=f"T_BURST_{i:02d}",
                noise_scenario="burst",
                generator_family="abrupt_switch",
                partition=_split(i),
                seed=10200 + i,
                num_rounds=num_rounds,
                correlation_strength=0.085 + 0.004 * (i % 4),
                hot_pair_idx=(3 + 2 * (i % 4)) % 12,
                readout_flip_prob=0.002,
                dropout_prob=0.015 if (i % 3 == 0) else 0.005,
            )
        )

    # Scenario D: Drifting (6 gradual_drift + 6 periodic_drift interleaved deterministically)
    for i in range(12):
        gen = "gradual_drift" if (i % 2 == 0) else "periodic_drift"
        plan.append(
            TrajectorySpec(
                trajectory_id=f"T_DRIFT_{i:02d}",
                noise_scenario="drifting",
                generator_family=gen,
                partition=_split(i),
                seed=10300 + i,
                num_rounds=num_rounds,
                correlation_strength=0.080 + 0.004 * (i % 4),
                hot_pair_idx=(2 + (i % 5)) % 12,
                readout_flip_prob=0.002,
                dropout_prob=0.015 if (i % 3 == 0) else 0.005,
            )
        )

    return plan


def _build_min_weight_lookup(H: np.ndarray) -> np.ndarray:
    """Return length-16 lookup table mapping 4-bit syndrome -> minimal-weight 9-bit data mask."""
    table = np.zeros(16, dtype=np.int32)
    best_w = np.full(16, 99, dtype=np.int32)
    for mask in range(1 << 9):
        w = mask.bit_count()
        err = np.array([(mask >> q) & 1 for q in range(9)], dtype=np.uint8)
        syn_bits = (H @ err) & 1
        syn = int(sum(int(syn_bits[c]) << c for c in range(4)))
        if w < best_w[syn]:
            best_w[syn] = w
            table[syn] = mask
    return table


def _syndrome_to_reference_correction(
    code: RotatedSurfaceCode,
    H: np.ndarray,
    logical_vec: np.ndarray,
    min_w_table: np.ndarray,
    syn: int,
    true_logical: int,
) -> int:
    """Return a valid correction mask whose syndrome equals `syn` and matches target logical class when available."""
    base_corr = int(min_w_table[syn & 0xF])
    base_log = int(sum(((base_corr >> q) & 1) * int(logical_vec[q]) for q in range(9)) & 1)
    if base_log == (true_logical & 1):
        return base_corr
    # Flip logical representative so correction remains syndrome-equivalent (H*corr == syn) with target logical class
    log_mask = int(sum((int(logical_vec[q]) & 1) << q for q in range(9)))
    return base_corr ^ log_mask


def _run_compiled_daemon_with_bridge(
    daemon_bin: Path,
    bridge_bin: Path,
    stim_bin: Path,
    truth_bin: Path,
    seed: int,
    num_rounds: int,
    window_rounds: int,
    work_dir: Path,
) -> Optional[Dict[str, float]]:
    """Optionally run compiled C++ avid_daemon + Verilator bridge over the exact `.bin` + `.truth.u16` stream."""
    if not (daemon_bin.is_file() and bridge_bin.is_file()):
        return None
    sock_path = work_dir / f"dq_{seed}.sock"
    if sock_path.exists():
        sock_path.unlink()
    bridge_proc = subprocess.Popen(
        [str(bridge_bin), "--socket", str(sock_path), "--max-clients", "4"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            if sock_path.exists():
                break
            time.sleep(0.02)
        if not sock_path.exists():
            return None
        metrics_json = work_dir / f"metrics_{seed}.json"
        cmd = [
            str(daemon_bin),
            "--backend", "sim",
            "--socket", str(sock_path),
            "--controller-mode", "avid_r2d2",
            "--controller-model-version", "2",
            "--calibration-mode", "on",
            "--calibration-rule", "hybrid_ab",
            "--calibration-shots", "256",
            "--stim-bin", str(stim_bin),
            "--truth-bin", str(truth_bin),
            "--window", str(window_rounds),
            "--rounds", str(num_rounds),
            "--seed", str(seed),
            "--metrics-out", str(metrics_json),
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        if res.returncode != 0 or not metrics_json.is_file():
            return None
        data = json.loads(metrics_json.read_text(encoding="utf-8"))
        return {
            "daemon_avid_ler": float(data.get("raw_avid_z_failures", 0)) / float(max(1, num_rounds)),
            "daemon_static_ler": float(data.get("raw_static_b0_failures", 0)) / float(max(1, num_rounds)),
            "daemon_commits": int(data.get("weight_bank_commits", 0)),
        }
    finally:
        bridge_proc.terminate()
        try:
            bridge_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            bridge_proc.kill()
        if sock_path.exists():
            sock_path.unlink()


def collect_main_dataset(
    out_dir: Path,
    num_rounds: int = 4096,
    use_rtl_daemon: bool = False,
) -> Dict[str, Any]:
    """Collect the full longer-duration dataset and write files under `out_dir` (e.g. `dataset/main`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = build_default_trajectory_plan(num_rounds=num_rounds)
    code = build_rotated_d3_code()

    oracle_z = LogicalClassDistributionEngine(basis="X")  # X checks detect Z errors
    oracle_x = LogicalClassDistributionEngine(basis="Z")  # Z checks detect X errors
    dp_model_z = CorrelatedNoiseModel(code=code, basis="X", include_measurement_faults=False)

    min_w_z = _build_min_weight_lookup(code.Hx)
    min_w_x = _build_min_weight_lookup(code.Hz)
    log_vec_z = np.asarray(code.logical_Z[0], dtype=np.uint8)
    log_vec_x = np.asarray(code.logical_X[0], dtype=np.uint8)

    shots_path = out_dir / "avid_dq_inputs_shots.csv"
    truth_path = out_dir / "avid_dq_truth_targets.csv"
    epochs_in_path = out_dir / "avid_dq_epochs_inputs.jsonl"
    epochs_true_path = out_dir / "avid_dq_true_theta_epochs.jsonl"
    traj_path = out_dir / "avid_dq_trajectories.csv"
    sha_manifest_path = out_dir / "dataset_sha256.json"

    git_sha = git_revision(REPO_ROOT)
    daemon_bin = REPO_ROOT / "software" / "build_native" / "avid_daemon"
    bridge_bin = REPO_ROOT / "emulator" / "verilator" / "models" / "avid_cosim_bridge"

    input_fields = [
        "record_id", "trajectory_id", "round_idx", "epoch_id", "code_distance",
        "noise_scenario", "generator_family", "partition", "seed",
        "s_x", "s_z", "s_x_prev", "s_z_prev", "valid_x", "valid_z", "calibration_flag",
    ]
    truth_fields = [
        "record_id", "trajectory_id", "round_idx", "code_distance",
        "noise_scenario", "generator_family", "partition", "seed",
        "err_z_mask", "err_x_mask", "readout_flip_x", "readout_flip_z",
        "physical_weight_z", "physical_weight_x",
        "logical_z", "logical_x", "joint_logical_class",
        "ref_corr_z", "ref_corr_x",
        "is_ambiguous_syndrome_z", "bayes_opt_l_z", "bayes_posterior_p1_z",
    ]
    traj_fields = [
        "trajectory_id", "noise_scenario", "generator_family", "partition", "seed",
        "num_rounds", "num_epochs", "correlation_strength", "hot_pair_idx",
        "readout_flip_prob", "dropout_prob", "valid_rounds", "ambiguous_rounds",
        "calibration_rounds", "empirical_static_ler", "bayes_floor_ler",
        "rtl_daemon_avid_ler", "rtl_daemon_static_ler", "rtl_daemon_commits",
        "stim_bin_sha256", "truth_u16_sha256", "git_commit",
    ]

    total_shots = 0
    total_valid = 0
    total_ambig = 0
    total_calib = 0
    total_epochs = 0

    with (
        open(shots_path, "w", newline="", encoding="utf-8") as f_in,
        open(truth_path, "w", newline="", encoding="utf-8") as f_tr,
        open(epochs_in_path, "w", encoding="utf-8") as f_ep_in,
        open(epochs_true_path, "w", encoding="utf-8") as f_ep_tr,
        open(traj_path, "w", newline="", encoding="utf-8") as f_tj,
        tempfile.TemporaryDirectory(prefix="avid_dq_stream_") as tmp_dir_str,
    ):
        tmp_dir = Path(tmp_dir_str)
        w_in = csv.DictWriter(f_in, fieldnames=input_fields)
        w_tr = csv.DictWriter(f_tr, fieldnames=truth_fields)
        w_tj = csv.DictWriter(f_tj, fieldnames=traj_fields)
        w_in.writeheader()
        w_tr.writeheader()
        w_tj.writeheader()

        for spec in plan:
            bundle = generate_canonical_stimulus(
                trial_id=spec.trajectory_id,
                seed=spec.seed,
                num_rounds=spec.num_rounds,
                noise_family=spec.generator_family,
                correlation_strength=spec.correlation_strength,
                hot_pair_idx=spec.hot_pair_idx,
                readout_flip_prob=spec.readout_flip_prob,
                dropout_prob=spec.dropout_prob,
                epoch_size=spec.window_rounds,
            )
            exported = export_stimulus_bundle(bundle, tmp_dir / spec.trajectory_id)

            daemon_res = None
            if use_rtl_daemon:
                daemon_res = _run_compiled_daemon_with_bridge(
                    daemon_bin=daemon_bin,
                    bridge_bin=bridge_bin,
                    stim_bin=Path(exported["bin"]),
                    truth_bin=Path(exported["truth_u16"]),
                    seed=spec.seed,
                    num_rounds=spec.num_rounds,
                    window_rounds=spec.window_rounds,
                    work_dir=tmp_dir,
                )

            obs_builder = ObservationBuilder(max_config_age_epochs=16)
            prev_theta_est = dp_model_z.default_theta.copy()
            s_x_prev = 0
            s_z_prev = 0

            # Precompute oracle lookup cache by mid-round or per-round theta (quantized to reduce calls)
            oracle_cache: Dict[Tuple[float, ...], Dict[str, Any]] = {}

            traj_valid = 0
            traj_ambig = 0
            traj_calib = 0
            static_err_count = 0
            bayes_floor_accum = 0.0

            n_epochs = spec.num_rounds // spec.window_rounds
            ep_sx_lists: List[List[int]] = [[] for _ in range(n_epochs)]
            ep_sz_lists: List[List[int]] = [[] for _ in range(n_epochs)]
            ep_vx_lists: List[List[bool]] = [[] for _ in range(n_epochs)]
            ep_vz_lists: List[List[bool]] = [[] for _ in range(n_epochs)]
            ep_true_thetas: List[List[np.ndarray]] = [[] for _ in range(n_epochs)]
            ep_static_fails = [0 for _ in range(n_epochs)]
            ep_bayes_floor_sum = [0.0 for _ in range(n_epochs)]

            for ev, tr in zip(bundle.events, bundle.truth):
                r = int(ev.round_idx)
                ep = r // spec.window_rounds
                pos_in_ep = r % spec.window_rounds
                cal_flag = 1 if (pos_in_ep >= spec.window_rounds - spec.calibration_per_epoch and ev.valid_x and ev.valid_z) else 0

                # Physical bitweights & logical flips from separated TruthRecord
                ez = int(tr.err_z_mask)
                ex = int(tr.err_x_mask)
                lz = int(sum(((ez >> q) & 1) * int(log_vec_z[q]) for q in range(9)) & 1)
                lx = int(sum(((ex >> q) & 1) * int(log_vec_x[q]) for q in range(9)) & 1)
                joint_l = (lx << 1) | lz

                # Reference syndrome-equivalent correction
                ref_corr_z = _syndrome_to_reference_correction(code, code.Hx, log_vec_z, min_w_z, ev.s_x, lz)
                ref_corr_x = _syndrome_to_reference_correction(code, code.Hz, log_vec_x, min_w_x, ev.s_z, lx)

                # Static baseline error (predicting Bayes-static minimal-weight class vs true lz)
                static_pred_mask_z = int(min_w_z[ev.s_x & 0xF])
                static_pred_lz = int(sum(((static_pred_mask_z >> q) & 1) * int(log_vec_z[q]) for q in range(9)) & 1)
                if static_pred_lz != lz:
                    static_err_count += 1
                    ep_static_fails[ep] += 1

                # Exact 32-state oracle posterior for this round's generating parameters
                tz_round = np.asarray(tr.true_theta_z_21, dtype=np.float64)
                cache_key = tuple(np.round(tz_round, 6).tolist())
                if cache_key not in oracle_cache:
                    oracle_cache[cache_key] = oracle_z.compute_posterior_and_oracle_ler(tz_round)
                orc = oracle_cache[cache_key]
                p1_z = float(orc["posterior_l_given_s"][ev.s_x & 0xF, 1])
                opt_lz = int(orc["optimal_logical_decision"][ev.s_x & 0xF])
                is_ambig = 1 if (0.15 <= p1_z <= 0.85) else 0
                bayes_floor_accum += float(orc["ler_oracle"])
                ep_bayes_floor_sum[ep] += float(orc["ler_oracle"])

                rec_id = f"{spec.trajectory_id}_R{r:04d}"
                in_row = strip_truth_for_decoder({
                    "record_id": rec_id,
                    "trajectory_id": spec.trajectory_id,
                    "round_idx": r,
                    "epoch_id": ep,
                    "code_distance": 3,
                    "noise_scenario": spec.noise_scenario,
                    "generator_family": spec.generator_family,
                    "partition": spec.partition,
                    "seed": spec.seed,
                    "s_x": int(ev.s_x),
                    "s_z": int(ev.s_z),
                    "s_x_prev": int(s_x_prev),
                    "s_z_prev": int(s_z_prev),
                    "valid_x": 1 if ev.valid_x else 0,
                    "valid_z": 1 if ev.valid_z else 0,
                    "calibration_flag": cal_flag,
                })
                w_in.writerow(in_row)
                w_tr.writerow({
                    "record_id": rec_id,
                    "trajectory_id": spec.trajectory_id,
                    "round_idx": r,
                    "code_distance": 3,
                    "noise_scenario": spec.noise_scenario,
                    "generator_family": spec.generator_family,
                    "partition": spec.partition,
                    "seed": spec.seed,
                    "err_z_mask": ez,
                    "err_x_mask": ex,
                    "readout_flip_x": int(tr.readout_flip_x),
                    "readout_flip_z": int(tr.readout_flip_z),
                    "physical_weight_z": ez.bit_count(),
                    "physical_weight_x": ex.bit_count(),
                    "logical_z": lz,
                    "logical_x": lx,
                    "joint_logical_class": joint_l,
                    "ref_corr_z": ref_corr_z,
                    "ref_corr_x": ref_corr_x,
                    "is_ambiguous_syndrome_z": is_ambig,
                    "bayes_opt_l_z": opt_lz,
                    "bayes_posterior_p1_z": f"{p1_z:.8f}",
                })

                s_x_prev = int(ev.s_x)
                s_z_prev = int(ev.s_z)
                total_shots += 1
                if ev.valid_x and ev.valid_z:
                    traj_valid += 1
                    total_valid += 1
                if is_ambig:
                    traj_ambig += 1
                    total_ambig += 1
                if cal_flag:
                    traj_calib += 1
                    total_calib += 1

                if ep < n_epochs:
                    ep_sx_lists[ep].append(int(ev.s_x))
                    ep_sz_lists[ep].append(int(ev.s_z))
                    ep_vx_lists[ep].append(bool(ev.valid_x))
                    ep_vz_lists[ep].append(bool(ev.valid_z))
                    ep_true_thetas[ep].append(tz_round)

            # Fit Layer-3 estimator per epoch + build canonical non-leaky 82-D observation
            for ep in range(n_epochs):
                sx_arr = np.asarray(ep_sx_lists[ep], dtype=np.int32)
                sz_arr = np.asarray(ep_sz_lists[ep], dtype=np.int32)
                vx_arr = np.asarray(ep_vx_lists[ep], dtype=bool)
                vz_arr = np.asarray(ep_vz_lists[ep], dtype=bool)

                valid_sx = sx_arr[vx_arr]
                counts_16 = np.bincount(valid_sx if len(valid_sx) > 0 else sx_arr, minlength=16).astype(np.float64)
                fit = dp_model_z.fit_lbfgs(
                    counts_16,
                    init_theta=prev_theta_est,
                    prior_lambda=0.05,
                    max_iter=50,
                )
                theta_hat = np.asarray(fit["theta_hat"], dtype=np.float64)
                prev_theta_est = theta_hat.copy()

                # Laplace posterior variance from exact Fisher Information Matrix + prior lambda
                dist_hat, jac_hat = dp_model_z.distribution_and_jacobian(theta_hat)
                n_obs = float(max(1, int(np.sum(counts_16))))
                inv_p = 1.0 / np.maximum(dist_hat, 1e-12)
                fim_hat = (n_obs * (jac_hat.T @ (inv_p[:, None] * jac_hat))) + 0.05 * n_obs * np.eye(21)
                cov_hat = np.linalg.inv(fim_hat + 1e-9 * np.eye(21))
                var_hat = np.clip(np.diag(cov_hat), 1e-8, 0.25)

                p_emp = counts_16 / n_obs
                tvd = 0.5 * float(np.sum(np.abs(p_emp - dist_hat)))
                prior_dist, _ = dp_model_z.distribution_and_jacobian(dp_model_z.default_theta)
                burst_score = 0.5 * float(np.sum(np.abs(p_emp - prior_dist)))

                built = obs_builder.build_from_posterior_and_syndromes(
                    posterior_packet={
                        "posterior_mean_21": theta_hat,
                        "posterior_var_21": var_hat,
                        "estimator_residual": tvd,
                    },
                    syndromes_x=sx_arr,
                    syndromes_z=sz_arr,
                    validity_mask_x=vx_arr,
                    validity_mask_z=vz_arr,
                    burst_score_override=burst_score,
                )
                obs_82 = built["observation_82"]
                ep_rec_id = f"{spec.trajectory_id}_E{ep:02d}"

                # Non-leaky inference-only epoch row
                f_ep_in.write(json.dumps({
                    "record_id": ep_rec_id,
                    "trajectory_id": spec.trajectory_id,
                    "epoch_id": ep,
                    "round_start": ep * spec.window_rounds,
                    "round_end": (ep + 1) * spec.window_rounds - 1,
                    "code_distance": 3,
                    "noise_scenario": spec.noise_scenario,
                    "generator_family": spec.generator_family,
                    "partition": spec.partition,
                    "seed": spec.seed,
                    "valid_rounds_x": int(np.sum(vx_arr)),
                    "valid_rounds_z": int(np.sum(vz_arr)),
                    "est_theta_z_21": [round(float(x), 8) for x in theta_hat],
                    "est_posterior_var_z_21": [round(float(x), 10) for x in var_hat],
                    "estimator_tvd": round(tvd, 8),
                    "burst_score": round(burst_score, 8),
                    "obs_82": [round(float(x), 8) for x in obs_82],
                }) + "\n")

                # Separated true parameters & empirical metrics row
                mean_true_theta = np.mean(np.stack(ep_true_thetas[ep], axis=0), axis=0)
                f_ep_tr.write(json.dumps({
                    "record_id": ep_rec_id,
                    "trajectory_id": spec.trajectory_id,
                    "epoch_id": ep,
                    "noise_scenario": spec.noise_scenario,
                    "generator_family": spec.generator_family,
                    "partition": spec.partition,
                    "seed": spec.seed,
                    "true_theta_z_21": [round(float(x), 8) for x in mean_true_theta],
                    "empirical_static_ler": round(float(ep_static_fails[ep]) / float(spec.window_rounds), 8),
                    "bayes_floor_ler": round(float(ep_bayes_floor_sum[ep]) / float(spec.window_rounds), 8),
                }) + "\n")
                total_epochs += 1

            w_tj.writerow({
                "trajectory_id": spec.trajectory_id,
                "noise_scenario": spec.noise_scenario,
                "generator_family": spec.generator_family,
                "partition": spec.partition,
                "seed": spec.seed,
                "num_rounds": spec.num_rounds,
                "num_epochs": n_epochs,
                "correlation_strength": spec.correlation_strength,
                "hot_pair_idx": spec.hot_pair_idx,
                "readout_flip_prob": spec.readout_flip_prob,
                "dropout_prob": spec.dropout_prob,
                "valid_rounds": traj_valid,
                "ambiguous_rounds": traj_ambig,
                "calibration_rounds": traj_calib,
                "empirical_static_ler": f"{float(static_err_count) / float(spec.num_rounds):.8f}",
                "bayes_floor_ler": f"{float(bayes_floor_accum) / float(spec.num_rounds):.8f}",
                "rtl_daemon_avid_ler": f"{daemon_res['daemon_avid_ler']:.8f}" if daemon_res else "not_run",
                "rtl_daemon_static_ler": f"{daemon_res['daemon_static_ler']:.8f}" if daemon_res else "not_run",
                "rtl_daemon_commits": daemon_res["daemon_commits"] if daemon_res else -1,
                "stim_bin_sha256": bundle.binary_sha256,
                "truth_u16_sha256": sha256_file(Path(exported["truth_u16"])),
                "git_commit": git_sha,
            })

    files_to_hash = [shots_path, truth_path, epochs_in_path, epochs_true_path, traj_path]
    sha_manifest = {
        "dataset_version": DATASET_VERSION,
        "git_commit": git_sha,
        "code_distance": 3,
        "trajectories": len(plan),
        "rounds_per_trajectory": num_rounds,
        "total_shots": total_shots,
        "total_epochs": total_epochs,
        "total_valid_both_bases": total_valid,
        "total_ambiguous_syndrome_z": total_ambig,
        "total_calibration_labelled": total_calib,
        "use_rtl_daemon": bool(use_rtl_daemon),
        "files": {
            p.name: {
                "path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in files_to_hash
        },
    }
    sha_manifest_path.write_text(json.dumps(sha_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[collect_dataset] Wrote {total_shots} shots across {len(plan)} trajectories "
        f"({total_epochs} epochs) to {out_dir} | sha_manifest={sha_manifest_path.name}"
    )
    return sha_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect longer-duration AVID-DQ dataset with SHA-256 checksums.")
    ap.add_argument("--out-dir", default="dataset/main")
    ap.add_argument("--rounds-per-trajectory", type=int, default=4096)
    ap.add_argument("--with-rtl-daemon", action="store_true")
    args = ap.parse_args()
    out_dir = REPO_ROOT / args.out_dir
    collect_main_dataset(out_dir=out_dir, num_rounds=args.rounds_per_trajectory, use_rtl_daemon=args.with_rtl_daemon)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
