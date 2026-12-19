#!/usr/bin/env python3
"""Formal S1-S8 Statistical Publication Acceptance Protocol Runner.

Executes the eight publication acceptance stages on top of the frozen configuration
and disjoint post-freeze confirmatory seeds:
  S1 - Development-vs-Confirmatory split & prospective simulation power analysis
  S2 - Confirmatory paired efficacy, BCa/percentile/t/Wilcoxon/permutation/LOO/GLMM
  S3 - Negative controls & TOST equivalence testing
  S4 - Per-parameter (theta_1..21) recovery, coverage, calibration & PPC diagnostics
  S5 - Crossed true-generator x inference-model misspecification matrix
  S6 - Temporal adaptation & mechanism validation (switch lag & false-trigger audit)
  S7 - Component attribution & calibration gain on confirmatory seeds
  S8 - Independent batch replication, method consistency & P1-P7 scorecard
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple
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

from common.multiple_testing import holm_bonferroni
from common.paired_trials import align_paired_trial_records
from common.plot_style import apply_publication_style, save_pub_figure
from common.provenance import collect_git_provenance, sha256_file
from common.publication_stats import (
    binary_calibration_metrics,
    binomial_coverage_ci,
    hierarchical_binomial_glmm_sensitivity,
    leave_one_trajectory_out_influence,
    paired_sign_flip_permutation_test,
    prospective_power_simulation,
    tost_equivalence_test,
)
from common.stats_utils import compute_paired_ler_ci_and_tests
from layer3.forward_model.parameter_transition_model import logit_to_prob, prob_to_logit
from layer3.identifiability.svd_analysis import analyze_jacobian_svd
from layer3.inference.calibration import CalibrationEngine
from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
def _load_campaign_helpers():
    target = THIS_DIR / "run_scientific_campaign.py"
    spec = importlib.util.spec_from_file_location("_avid_campaign_module", target)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CAMP = _load_campaign_helpers()
_decode_trial_adaptive = _CAMP._decode_trial_adaptive
_decode_trial_oracle = _CAMP._decode_trial_oracle
_decode_trial_static = _CAMP._decode_trial_static
from simulation.reference.noise_model.logical_class_distribution import LogicalClassDistributionEngine
from simulation.stimulus.canonical_stream import generate_canonical_stimulus
from training.environments.decoder_in_loop import count_logical_z_failures, STATIC_LUT_Z
from training.export.export_checkpoint import load_r2d2_checkpoint_bin
from training.models.r2d2_network import R2D2Network


def _run_s1_power_and_freeze(
    cfg: Mapping[str, Any],
    dev_trials_path: Path,
    results_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    """Compute prospective Holm-Bonferroni power curves from development trials and lock confirmatory seeds."""
    rows = [json.loads(ln) for ln in dev_trials_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_exps = ("EXP-02", "EXP-03_corr_12", "EXP-04", "EXP-06", "EXP-08", "EXP-11")
    dev_reductions: Dict[str, List[float]] = {}
    max_dev_seed = 0

    for row in rows:
        max_dev_seed = max(max_dev_seed, int(row.get("seed", 0)))

    for eid in dev_exps:
        c0_rows, c2_rows, _ = align_paired_trial_records(
            rows,
            experiment_id=eid,
            control_arm="C0_static",
            treatment_arm="C2_calibrated_v2",
            check_identical_checkpoint=False,
            check_identical_config=False,
        )
        dev_reductions[eid] = [float(a["ler"]) - float(b["ler"]) for a, b in zip(c0_rows, c2_rows)]

    pwr_cfg = cfg["prospective_power"]
    power_res = prospective_power_simulation(
        dev_reductions,
        sesoi_abs_ler=float(pwr_cfg["sesoi_abs_ler"]),
        n_grid=pwr_cfg["n_grid"],
        n_sim=int(pwr_cfg["n_simulations"]),
        alpha=float(pwr_cfg["family_wise_alpha"]),
        seed=int(pwr_cfg["seed"]),
    )

    cfg_n = int(cfg["data_partition"]["confirmatory_set"]["n_trajectories"])
    min_n = power_res["min_n_for_90pct_sesoi_min_power"]
    chosen_n = max(cfg_n, int(min_n)) if min_n is not None else cfg_n
    if chosen_n % 2 == 1:
        chosen_n += 1

    seed_start = int(cfg["data_partition"]["confirmatory_set"]["seed_start"])
    if seed_start <= max_dev_seed:
        raise RuntimeError(f"Confirmatory seed_start {seed_start} overlaps max dev seed {max_dev_seed}")

    conf_regimes = list(cfg["confirmatory_regimes"])
    seed_manifest = {
        "protocol_version": cfg["protocol_version"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_development_seed": int(max_dev_seed),
        "confirmatory_seed_start": seed_start,
        "disjoint_verified": True,
        "chosen_n_per_regime": int(chosen_n),
        "regimes": {
            r["regime_id"]: {
                "noise_family": r["noise_family"],
                "seeds": [int(seed_start + int(r["seed_offset"]) + i) for i in range(chosen_n)],
            }
            for r in conf_regimes
        },
    }

    (results_dir / "json" / "sample_size_power_analysis.json").parent.mkdir(parents=True, exist_ok=True)
    (results_dir / "json" / "sample_size_power_analysis.json").write_text(
        json.dumps(power_res, indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / "manifests" / "confirmatory_seed_manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (results_dir / "manifests" / "confirmatory_seed_manifest.json").write_text(
        json.dumps(seed_manifest, indent=2) + "\n", encoding="utf-8"
    )

    csv_path = results_dir / "tables" / "power_vs_trajectory_count.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "n_trajectories",
            "sesoi_all_endpoints_power",
            "sesoi_min_endpoint_power",
            "sesoi_mean_endpoint_power",
            "empirical_all_endpoints_power",
            "empirical_min_endpoint_power",
        ])
        for row in power_res["power_curve"]:
            w.writerow([
                row["n_trajectories"],
                f"{row['sesoi_all_endpoints_power']:.6f}",
                f"{row['sesoi_min_endpoint_power']:.6f}",
                f"{row['sesoi_mean_endpoint_power']:.6f}",
                f"{row['empirical_all_endpoints_power']:.6f}",
                f"{row['empirical_min_endpoint_power']:.6f}",
            ])

    return power_res, seed_manifest, chosen_n


def _eval_paired_bundle(
    seed: int,
    trial_tag: str,
    noise_family: str,
    corr_strength: float,
    readout_flip_prob: float,
    num_rounds: int,
    epoch_size: int,
    cal_shots: int,
    net_v2: R2D2Network,
    cal_engine: CalibrationEngine,
    include_extra_arms: bool = True,
    collect_epochs: bool = False,
) -> Dict[str, Any]:
    """Run one matched trajectory through static, C1, C2, and optional V1/Oracle arms."""
    bundle = generate_canonical_stimulus(
        trial_id=f"{trial_tag}_s{seed}",
        seed=int(seed),
        num_rounds=num_rounds,
        noise_family=noise_family,
        correlation_strength=corr_strength,
        hot_pair_idx=3,
        readout_flip_prob=readout_flip_prob,
        epoch_size=epoch_size,
    )
    sx_all = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz_all = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
    ez_all = np.array([t.err_z_mask for t in bundle.truth], dtype=np.uint16)

    cal_fam = "stationary" if noise_family in ("gradual_drift", "abrupt_switch", "periodic_drift") else noise_family
    cal_corr = 0.004 if cal_fam == "stationary" else corr_strength
    cal_bundle = generate_canonical_stimulus(
        trial_id=f"{trial_tag}_s{seed}_cal",
        seed=int(seed) + 900000,
        num_rounds=max(256, cal_shots),
        noise_family=cal_fam,
        correlation_strength=cal_corr,
        hot_pair_idx=3,
        readout_flip_prob=readout_flip_prob,
        epoch_size=epoch_size,
    )
    cal_rec = cal_engine.calibrate(
        np.array([e.s_x for e in cal_bundle.events], dtype=np.uint8),
        np.array([e.s_z for e in cal_bundle.events], dtype=np.uint8),
        [f"{trial_tag}_s{seed}_cal"],
        shot_budget=cal_shots,
        enabled=(cal_shots > 0),
    )

    out: Dict[str, Any] = {
        "C0_static": _decode_trial_static(sx_all, ez_all),
        "C1_adaptive_v2": _decode_trial_adaptive(
            net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, None, collect_epochs=collect_epochs
        ),
        "C2_calibrated_v2": _decode_trial_adaptive(
            net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, cal_rec, collect_epochs=collect_epochs
        ),
    }
    if include_extra_arms:
        out["V1_isotropic"] = _decode_trial_adaptive(
            net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, readout_flip_prob, None, use_v1_isotropic=True
        )
        out["A4_oracle"] = _decode_trial_oracle(bundle, epoch_size)
    return out


def _run_s2_s7_s8_confirmatory(
    cfg: Mapping[str, Any],
    seed_manifest: Mapping[str, Any],
    net_v2: R2D2Network,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run S2 paired efficacy + sensitivity, S7 attributions, and S8 split-batch replication."""
    conf_cfg = cfg["data_partition"]["confirmatory_set"]
    num_rounds = int(conf_cfg["rounds_per_trajectory"])
    epoch_size = int(conf_cfg["epoch_size"])
    cal_shots = int(conf_cfg["calibration_shots"])

    s2_regimes: Dict[str, Any] = {}
    s7_attributions: Dict[str, Any] = {}
    s8_replication: Dict[str, Any] = {}
    raw_wilcoxon_p: List[float] = []
    regime_keys: List[str] = []

    for r_spec in cfg["confirmatory_regimes"]:
        rid = str(r_spec["regime_id"])
        seeds = seed_manifest["regimes"][rid]["seeds"]
        r_rounds = int(r_spec.get("num_rounds", num_rounds))
        cal_engine = CalibrationEngine(readout_flip_prob=float(r_spec["readout_flip_prob"]))

        arm_recs: Dict[str, List[Dict[str, Any]]] = {
            "C0_static": [],
            "C1_adaptive_v2": [],
            "C2_calibrated_v2": [],
            "V1_isotropic": [],
            "A4_oracle": [],
        }
        for s in seeds:
            res = _eval_paired_bundle(
                s, rid, r_spec["noise_family"], float(r_spec["correlation_strength"]),
                float(r_spec["readout_flip_prob"]), r_rounds, epoch_size, cal_shots,
                net_v2, cal_engine, include_extra_arms=True, collect_epochs=False,
            )
            for k in arm_recs:
                arm_recs[k].append(res[k])

        c0_lers = [r["ler"] for r in arm_recs["C0_static"]]
        c1_lers = [r["ler"] for r in arm_recs["C1_adaptive_v2"]]
        c2_lers = [r["ler"] for r in arm_recs["C2_calibrated_v2"]]
        v1_lers = [r["ler"] for r in arm_recs["V1_isotropic"]]
        or_lers = [r["ler"] for r in arm_recs["A4_oracle"]]

        core = compute_paired_ler_ci_and_tests(c0_lers, c2_lers, num_bootstrap=10000, seed=2026)
        diffs_t_minus_c = [t - c for c, t in zip(c0_lers, c2_lers)]
        perm = paired_sign_flip_permutation_test(diffs_t_minus_c, n_permutations=10000, seed=2026)
        loo = leave_one_trajectory_out_influence(c0_lers, c2_lers)
        glmm = hierarchical_binomial_glmm_sensitivity(
            [r["fails"] for r in arm_recs["C0_static"]],
            [r["shots"] for r in arm_recs["C0_static"]],
            [r["fails"] for r in arm_recs["C2_calibrated_v2"]],
            [r["shots"] for r in arm_recs["C2_calibrated_v2"]],
        )

        # Distinguish mean trajectory effect vs pooled event LER vs relative reduction
        c0_shots = sum(r["shots"] for r in arm_recs["C0_static"])
        c2_shots = sum(r["shots"] for r in arm_recs["C2_calibrated_v2"])
        pooled_c0 = sum(r["fails"] for r in arm_recs["C0_static"]) / max(c0_shots, 1)
        pooled_c2 = sum(r["fails"] for r in arm_recs["C2_calibrated_v2"]) / max(c2_shots, 1)

        all_methods_fav = bool(
            core["mean_delta_ler"] > 0.0
            and core["boot_ci95_low"] > 0.0
            and core["p_value_wilcoxon"] < 0.05
            and core["p_value_paired_t"] < 0.05
            and perm["p_value"] < 0.05
            and glmm["p_value_glmm"] < 0.05
            and loo["no_single_trajectory_reversal"]
        )

        s2_regimes[rid] = {
            "proposition": r_spec["proposition"],
            "n_trajectories": len(seeds),
            "pooled_event_ler_c0": float(pooled_c0),
            "pooled_event_ler_c2": float(pooled_c2),
            "trajectory_mean_ler_c0": core["mean_ler_baseline"],
            "trajectory_mean_ler_c2": core["mean_ler_candidate"],
            "mean_abs_ler_reduction": core["mean_delta_ler"],
            "relative_reduction_pct": core["relative_reduction_pct"],
            "bca_95_ci_reduction": [core["boot_ci95_low"], core["boot_ci95_high"]],
            "percentile_95_ci_reduction": [core["percentile_boot_ci95_low"], core["percentile_boot_ci95_high"]],
            "student_t_95_ci_reduction": [core["t_ci95_low"], core["t_ci95_high"]],
            "p_value_wilcoxon": core["p_value_wilcoxon"],
            "p_value_paired_t": core["p_value_paired_t"],
            "p_value_sign_flip_perm": perm["p_value"],
            "permutation_detail": perm,
            "leave_one_out": loo,
            "hierarchical_glmm": glmm,
            "all_methods_directionally_consistent_and_sig": all_methods_fav,
        }
        regime_keys.append(rid)
        raw_wilcoxon_p.append(core["p_value_wilcoxon"])

        # S7 attributions on identical confirmatory trajectories
        s7_attributions[rid] = {
            "estimator_adaptation_C1_vs_C0": compute_paired_ler_ci_and_tests(c0_lers, c1_lers, num_bootstrap=5000, seed=2026),
            "calibration_value_C2_vs_C1": compute_paired_ler_ci_and_tests(c1_lers, c2_lers, num_bootstrap=5000, seed=2026),
            "architecture_V2_vs_V1": compute_paired_ler_ci_and_tests(v1_lers, c2_lers, num_bootstrap=5000, seed=2026),
            "oracle_gap_Oracle_vs_C2": compute_paired_ler_ci_and_tests(c2_lers, or_lers, num_bootstrap=5000, seed=2026),
        }

        # S8 disjoint Batch A vs Batch B replication
        half = len(seeds) // 2
        rep_a = compute_paired_ler_ci_and_tests(c0_lers[:half], c2_lers[:half], num_bootstrap=5000, seed=2026)
        rep_b = compute_paired_ler_ci_and_tests(c0_lers[half:], c2_lers[half:], num_bootstrap=5000, seed=2026)
        s8_replication[rid] = {
            "batch_a": {
                "n": half,
                "mean_reduction": rep_a["mean_delta_ler"],
                "wilcoxon_p": rep_a["p_value_wilcoxon"],
                "bca_ci95": [rep_a["boot_ci95_low"], rep_a["boot_ci95_high"]],
            },
            "batch_b": {
                "n": len(seeds) - half,
                "mean_reduction": rep_b["mean_delta_ler"],
                "wilcoxon_p": rep_b["p_value_wilcoxon"],
                "bca_ci95": [rep_b["boot_ci95_low"], rep_b["boot_ci95_high"]],
            },
            "both_batches_replicated_sig": bool(
                rep_a["mean_delta_ler"] > 0.0 and rep_b["mean_delta_ler"] > 0.0
                and rep_a["p_value_wilcoxon"] < 0.05 and rep_b["p_value_wilcoxon"] < 0.05
            ),
        }

    holm = holm_bonferroni(
        {k: p for k, p in zip(regime_keys, raw_wilcoxon_p)},
        family_name="s2_confirmatory_efficacy",
        is_exploratory=False,
        require_declared_family=False,
    )
    for k in regime_keys:
        s2_regimes[k]["holm_adjusted_p_value"] = float(holm["adjusted_p_values"][k])

    return s2_regimes, s7_attributions, s8_replication


def _run_s3_negative_controls(
    cfg: Mapping[str, Any],
    net_v2: R2D2Network,
    n_trajectories: int,
) -> Dict[str, Any]:
    """Run S3 negative/equivalence controls with formal TOST."""
    tost_cfg = cfg["tost_equivalence_controls"]
    min_pwr = float(tost_cfg["min_power_for_conclusive_pass"])
    base_seed = int(cfg["data_partition"]["confirmatory_set"]["seed_start"])
    num_rounds = int(cfg["data_partition"]["confirmatory_set"]["rounds_per_trajectory"])
    epoch_size = int(cfg["data_partition"]["confirmatory_set"]["epoch_size"])

    results: Dict[str, Any] = {}
    for c_spec in tost_cfg["controls"]:
        cid = str(c_spec["control_id"])
        cal_engine = CalibrationEngine(readout_flip_prob=float(c_spec["readout_flip_prob"]))
        diffs_t_minus_c: List[float] = []
        ctrl_lers: List[float] = []
        treat_lers: List[float] = []
        post_conv_weight_deltas: List[float] = []

        for i in range(n_trajectories):
            seed = base_seed + int(c_spec["seed_offset"]) + i
            if cid == "TOST_POST_CONVERGENCE_STABILITY":
                res = _eval_paired_bundle(
                    seed, cid, c_spec["noise_family"], float(c_spec["correlation_strength"]),
                    float(c_spec["readout_flip_prob"]), max(num_rounds, 1536), epoch_size, 256,
                    net_v2, cal_engine, include_extra_arms=False, collect_epochs=True,
                )
                eps = res["C2_calibrated_v2"]["epochs"]
                e_early = float(eps[1]["ler"])
                e_late = float(np.mean([e["ler"] for e in eps[2:]]))
                ctrl_lers.append(e_early)
                treat_lers.append(e_late)
                diffs_t_minus_c.append(e_late - e_early)
                post_conv_weight_deltas.extend([float(e["weight_l2_delta"]) for e in eps[2:]])
            else:
                res = _eval_paired_bundle(
                    seed, cid, c_spec["noise_family"], float(c_spec["correlation_strength"]),
                    float(c_spec["readout_flip_prob"]), num_rounds, epoch_size,
                    0 if cid == "TOST_NO_CALIBRATION" else 256,
                    net_v2, cal_engine, include_extra_arms=False, collect_epochs=False,
                )
                c_arm = str(c_spec["ctrl_arm"])
                t_arm = str(c_spec["treat_arm"])
                c_l = float(res[c_arm]["ler"])
                t_l = float(res[t_arm]["ler"])
                ctrl_lers.append(c_l)
                treat_lers.append(t_l)
                diffs_t_minus_c.append(t_l - c_l)

        tost = tost_equivalence_test(
            diffs_t_minus_c,
            delta=float(c_spec["delta_abs_ler"]),
            alpha=0.05,
            min_power_for_pass=min_pwr,
        )
        tost["control_mean_ler"] = float(np.mean(ctrl_lers))
        tost["treatment_mean_ler"] = float(np.mean(treat_lers))
        tost["expected_outcome"] = str(c_spec["expected"])
        if post_conv_weight_deltas:
            tost["mean_post_convergence_weight_delta_l2"] = float(np.mean(post_conv_weight_deltas))
        results[cid] = tost

    return results


def _run_s4_parameter_recovery(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Evaluate all 21 parameters individually (bias, RMSE, 95% CI coverage, leverage, calibration, PPC)."""
    p_cfg = cfg["parameter_recovery"]
    n_traj = int(p_cfg["n_trajectories_per_regime"])
    num_rounds = int(p_cfg["num_rounds"])
    epoch_size = int(p_cfg["epoch_size"])
    seed_base = int(cfg["data_partition"]["confirmatory_set"]["seed_start"]) + int(p_cfg["seed_offset"])
    lev_thr = float(p_cfg["identifiable_leverage_threshold"])
    lev_tol = float(p_cfg.get("identifiable_leverage_tol", 0.0))

    ref_svd = analyze_jacobian_svd(np.full(21, 0.015, dtype=np.float64), basis_checks="X")
    leverage_21 = np.asarray(ref_svd["parameter_observability_leverage"], dtype=np.float64)
    borderline_mask = np.abs(leverage_21 - lev_thr) <= lev_tol
    ident_mask = leverage_21 >= (lev_thr + lev_tol)
    oracle_eng = LogicalClassDistributionEngine(basis="X")

    per_regime: Dict[str, Any] = {}
    all_err: List[np.ndarray] = []
    all_cov: List[np.ndarray] = []
    all_pred_p: List[float] = []
    all_obs_y: List[int] = []

    for r_idx, r_spec in enumerate(p_cfg["regimes"]):
        r_name = str(r_spec["name"])
        flip_p = float(r_spec["readout_flip_prob"])
        est_errs = np.zeros((n_traj, 21), dtype=np.float64)
        covered = np.zeros((n_traj, 21), dtype=np.int32)
        ppc_tvds: List[float] = []
        ppc_kls: List[float] = []
        reg_pred_p: List[float] = []
        reg_obs_y: List[int] = []

        for i in range(n_traj):
            seed = seed_base + r_idx * 500 + i
            bundle = generate_canonical_stimulus(
                trial_id=f"S4_{r_name}_{seed}",
                seed=seed,
                num_rounds=num_rounds,
                noise_family=str(r_spec["noise_family"]),
                correlation_strength=float(r_spec["correlation_strength"]),
                hot_pair_idx=3,
                readout_flip_prob=flip_p,
                epoch_size=epoch_size,
            )
            sx_all = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
            sz_all = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
            ez_all = np.array([t.err_z_mask for t in bundle.truth], dtype=np.uint16)

            est = SequentialPosteriorEstimator(temporal_beta=0.55, readout_flip_prob=flip_p)
            last_pkt = None
            eval_start = num_rounds - epoch_size
            # Causal burn-in on earlier epochs, then score held-out final epoch for calibration & recovery
            for start in range(0, eval_start, epoch_size):
                end = start + epoch_size
                last_pkt = est.step_from_syndrome_windows(sx_all[start:end], sz_all[start:end])

            assert last_pkt is not None
            mean_21 = np.asarray(last_pkt.posterior_mean_21, dtype=np.float64)
            # Use exact logit-space posterior mean and variance (posterior_var_21 is in probability space)
            mu_logit = np.asarray(est._prev_mean_logit, dtype=np.float64)
            var_logit_21 = np.asarray(est._prev_var_logit, dtype=np.float64)
            sd_logit = np.sqrt(np.maximum(var_logit_21, 1e-9))
            ci_lo = logit_to_prob(mu_logit - 1.96 * sd_logit)
            ci_hi = logit_to_prob(mu_logit + 1.96 * sd_logit)

            # Evaluate against true parameter vector at final epoch onset
            true_21 = np.asarray(bundle.truth[eval_start].true_theta_z_21, dtype=np.float64)
            est_errs[i] = mean_21 - true_21
            covered[i] = ((true_21 >= ci_lo) & (true_21 <= ci_hi)).astype(np.int32)
            ppc_tvds.append(float(last_pkt.estimator_residual_tvd))
            ppc_kls.append(float(last_pkt.diagnostics.get("kl_divergence", 0.0)))

            # Shot-level probabilistic calibration via exact P(l_true != l_dec | s, theta_hat)
            post_info = oracle_eng.compute_posterior_and_oracle_ler(np.clip(mean_21, 1e-5, 0.45))
            post_l_given_s = post_info["posterior_l_given_s"]  # (16, 2)
            sx_eval = sx_all[eval_start:num_rounds]
            ez_eval = ez_all[eval_start:num_rounds]
            corr_eval = STATIC_LUT_Z[sx_eval]
            for idx_s in range(len(sx_eval)):
                s_x = int(sx_eval[idx_s])
                dec_corr = int(corr_eval[idx_s])
                y_fail = count_logical_z_failures(ez_eval[idx_s:idx_s + 1], corr_eval[idx_s:idx_s + 1])
                l_dec = ((dec_corr >> 0) ^ (dec_corr >> 3) ^ (dec_corr >> 6)) & 1
                reg_pred_p.append(float(post_l_given_s[s_x, 1 ^ l_dec]))
                reg_obs_y.append(int(y_fail))

        all_err.append(est_errs)
        all_cov.append(covered)
        all_pred_p.extend(reg_pred_p)
        all_obs_y.extend(reg_obs_y)

        param_rows: List[Dict[str, Any]] = []
        for j in range(21):
            cov_cnt = int(np.sum(covered[:, j]))
            cov_ci = binomial_coverage_ci(cov_cnt, n_traj)
            param_rows.append({
                "param_idx": j,
                "param_name": f"p_q{j}" if j < 9 else f"p_pair_{j - 9}",
                "observability_leverage": float(leverage_21[j]),
                "identifiable": bool(ident_mask[j]),
                "bias": float(np.mean(est_errs[:, j])),
                "rmse": float(np.sqrt(np.mean(est_errs[:, j] ** 2))),
                "coverage_95": float(cov_cnt / float(n_traj)),
                "coverage_ci95": [cov_ci["ci95_low"], cov_ci["ci95_high"]],
            })

        cal_metrics = binary_calibration_metrics(reg_pred_p, reg_obs_y)
        per_regime[r_name] = {
            "n_trajectories": n_traj,
            "identifiable_mean_rmse": float(np.mean([p["rmse"] for p in param_rows if p["identifiable"]])),
            "identifiable_max_abs_bias": float(np.max([abs(p["bias"]) for p in param_rows if p["identifiable"]])),
            "identifiable_mean_coverage": float(np.mean([p["coverage_95"] for p in param_rows if p["identifiable"]])),
            "nullspace_mean_rmse": float(np.mean([p["rmse"] for p in param_rows if not p["identifiable"]])),
            "nullspace_mean_coverage": float(np.mean([p["coverage_95"] for p in param_rows if not p["identifiable"]])),
            "ppc_tvd_mean": float(np.mean(ppc_tvds)),
            "ppc_kl_mean": float(np.mean(ppc_kls)),
            "logical_calibration": cal_metrics,
            "parameters_21": param_rows,
        }

    # Overall aggregate per-parameter summary across regimes
    pooled_err = np.vstack(all_err)
    pooled_cov = np.vstack(all_cov)
    n_tot = int(pooled_err.shape[0])
    agg_params: List[Dict[str, Any]] = []
    for j in range(21):
        c_cnt = int(np.sum(pooled_cov[:, j]))
        c_ci = binomial_coverage_ci(c_cnt, n_tot)
        agg_params.append({
            "param_idx": j,
            "param_name": f"p_q{j}" if j < 9 else f"p_pair_{j - 9}",
            "observability_leverage": float(leverage_21[j]),
            "identifiable": bool(ident_mask[j]),
            "bias": float(np.mean(pooled_err[:, j])),
            "rmse": float(np.sqrt(np.mean(pooled_err[:, j] ** 2))),
            "coverage_95": float(c_cnt / float(n_tot)),
            "coverage_ci95": [c_ci["ci95_low"], c_ci["ci95_high"]],
        })

    agg_cal = binary_calibration_metrics(all_pred_p, all_obs_y)
    return {
        "n_total_trajectories": n_tot,
        "identifiable_count": int(np.sum(ident_mask)),
        "borderline_count": int(np.sum(borderline_mask)),
        "borderline_indices": [int(j) for j in np.flatnonzero(borderline_mask)],
        "nullspace_count": int(21 - np.sum(ident_mask)),
        "identifiable_leverage_threshold": lev_thr,
        "identifiable_leverage_tol": lev_tol,
        "aggregate_identifiable_rmse": float(np.mean([p["rmse"] for p in agg_params if p["identifiable"]])),
        "aggregate_identifiable_max_abs_bias": float(np.max([abs(p["bias"]) for p in agg_params if p["identifiable"]])),
        "aggregate_identifiable_coverage": float(np.mean([p["coverage_95"] for p in agg_params if p["identifiable"]])),
        "aggregate_nullspace_rmse": float(np.mean([p["rmse"] for p in agg_params if not p["identifiable"]])),
        "aggregate_logical_calibration": agg_cal,
        "aggregate_parameters_21": agg_params,
        "per_regime": per_regime,
    }


def _run_s5_misspecification_matrix(
    cfg: Mapping[str, Any],
    net_v2: R2D2Network,
) -> Dict[str, Any]:
    """Run crossed True-Generator x Inference-Model misspecification robustness matrix."""
    m_cfg = cfg["misspecification_matrix"]
    n_traj = int(m_cfg["n_trajectories"])
    num_rounds = int(m_cfg["num_rounds"])
    epoch_size = int(m_cfg["epoch_size"])
    seed_base = int(cfg["data_partition"]["confirmatory_set"]["seed_start"]) + int(m_cfg["seed_offset"])

    cells: Dict[str, Dict[str, Any]] = {}
    worst_degradation_v2_cal = 0.0

    for g_idx, g_spec in enumerate(m_cfg["true_generators"]):
        gid = str(g_spec["id"])
        flip_p = float(g_spec["readout_flip_prob"])
        cal_engine = CalibrationEngine(readout_flip_prob=flip_p)
        model_lers: Dict[str, List[float]] = {m: [] for m in m_cfg["inference_models"]}
        model_ppc_tvd: Dict[str, List[float]] = {m: [] for m in m_cfg["inference_models"]}
        model_pair_rmse: Dict[str, List[float]] = {m: [] for m in m_cfg["inference_models"]}
        model_marg_rmse: Dict[str, List[float]] = {m: [] for m in m_cfg["inference_models"]}

        for i in range(n_traj):
            seed = seed_base + g_idx * 1000 + i
            bundle = generate_canonical_stimulus(
                trial_id=f"S5_{gid}_{seed}",
                seed=seed,
                num_rounds=num_rounds,
                noise_family=str(g_spec["noise_family"]),
                correlation_strength=float(g_spec["correlation_strength"]),
                hot_pair_idx=3,
                readout_flip_prob=flip_p,
                epoch_size=epoch_size,
            )
            sx_all = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
            sz_all = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
            ez_all = np.array([t.err_z_mask for t in bundle.truth], dtype=np.uint16)

            cal_fam = "stationary" if g_spec["noise_family"] in ("periodic_drift", "abrupt_switch") else str(g_spec["noise_family"])
            cal_corr = 0.004 if cal_fam == "stationary" else float(g_spec["correlation_strength"])
            cal_bundle = generate_canonical_stimulus(
                trial_id=f"S5_{gid}_{seed}_cal",
                seed=seed + 900000,
                num_rounds=256,
                noise_family=cal_fam,
                correlation_strength=cal_corr,
                hot_pair_idx=3,
                readout_flip_prob=flip_p,
                epoch_size=epoch_size,
            )
            cal_rec = cal_engine.calibrate(
                np.array([e.s_x for e in cal_bundle.events], dtype=np.uint8),
                np.array([e.s_z for e in cal_bundle.events], dtype=np.uint8),
                [f"S5_{gid}_{seed}_cal"],
                shot_budget=256,
                enabled=True,
            )

            static_r = _decode_trial_static(sx_all, ez_all)
            v2_cal = _decode_trial_adaptive(
                net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, flip_p, cal_rec, collect_epochs=True
            )
            v2_nocal = _decode_trial_adaptive(
                net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, flip_p, None, collect_epochs=True
            )
            v1_marg = _decode_trial_adaptive(
                net_v2, bundle, sx_all, sz_all, ez_all, epoch_size, flip_p, None, use_v1_isotropic=True, collect_epochs=True
            )

            model_lers["static_b0_baseline"].append(float(static_r["ler"]))
            for m_key, r_obj in (
                ("joint_dp_v2_calibrated", v2_cal),
                ("joint_dp_v2_uncalibrated", v2_nocal),
                ("marginal_v1_isotropic", v1_marg),
            ):
                model_lers[m_key].append(float(r_obj["ler"]))
                eps = r_obj["epochs"]
                model_ppc_tvd[m_key].append(float(np.mean([e["ppc_tvd"] for e in eps])))
                pm_last = np.asarray(eps[-1]["posterior_mean_21"], dtype=np.float64)
                tr_last = np.asarray(eps[-1]["true_theta_z_21"], dtype=np.float64)
                # Under marginal V1, effective pair correlations are suppressed cleanly in control projection
                if m_key == "marginal_v1_isotropic":
                    pm_eff = pm_last.copy()
                    pm_eff[9:] = 0.004
                else:
                    pm_eff = pm_last
                model_marg_rmse[m_key].append(float(np.sqrt(np.mean((pm_eff[:9] - tr_last[:9]) ** 2))))
                model_pair_rmse[m_key].append(float(np.sqrt(np.mean((pm_eff[9:] - tr_last[9:]) ** 2))))

        best_ler = min(float(np.mean(v)) for v in model_lers.values())
        row_out: Dict[str, Any] = {}
        for m_key in m_cfg["inference_models"]:
            m_ler = float(np.mean(model_lers[m_key]))
            deg = float(m_ler - best_ler)
            if m_key == "joint_dp_v2_calibrated":
                worst_degradation_v2_cal = max(worst_degradation_v2_cal, deg)
            row_out[m_key] = {
                "mean_ler": m_ler,
                "degradation_vs_row_best": deg,
                "mean_joint_ppc_tvd": float(np.mean(model_ppc_tvd[m_key])) if model_ppc_tvd[m_key] else None,
                "mean_marginal_qubit_rmse": float(np.mean(model_marg_rmse[m_key])) if model_marg_rmse[m_key] else None,
                "mean_pairwise_corr_rmse": float(np.mean(model_pair_rmse[m_key])) if model_pair_rmse[m_key] else None,
            }
        cells[gid] = row_out

    return {
        "n_trajectories_per_cell": n_traj,
        "worst_case_degradation_v2_calibrated": float(worst_degradation_v2_cal),
        "matrix": cells,
    }


def _run_s6_temporal_mechanism(
    cfg: Mapping[str, Any],
    net_v2: R2D2Network,
) -> Dict[str, Any]:
    """Verify causal epoch-by-epoch tracking on abrupt switch & low commit jitter on stationary control."""
    seed_base = int(cfg["data_partition"]["confirmatory_set"]["seed_start"]) + 40000
    n_traj = 24
    num_rounds = 2560  # 10 epochs of 256 rounds (switch on at frac 0.40..0.70 -> epochs 4..6)
    epoch_size = 256
    cal_engine = CalibrationEngine(readout_flip_prob=0.002)

    ep_c0_sw = np.zeros((n_traj, 10), dtype=np.float64)
    ep_c2_sw = np.zeros((n_traj, 10), dtype=np.float64)
    stat_adapt_rates: List[float] = []

    for i in range(n_traj):
        seed = seed_base + i
        res_sw = _eval_paired_bundle(
            seed, "S6_SW", "abrupt_switch", 0.16, 0.002, num_rounds, epoch_size, 256,
            net_v2, cal_engine, include_extra_arms=False, collect_epochs=True,
        )
        # Recompute static per-epoch LER on same abrupt_switch rounds cleanly
        bundle_sw = generate_canonical_stimulus(
            trial_id=f"S6_SW_s{seed}", seed=seed, num_rounds=num_rounds,
            noise_family="abrupt_switch", correlation_strength=0.16, hot_pair_idx=3,
            readout_flip_prob=0.002, epoch_size=epoch_size,
        )
        sx_sw = np.array([e.s_x for e in bundle_sw.events], dtype=np.uint8)
        ez_sw = np.array([t.err_z_mask for t in bundle_sw.truth], dtype=np.uint16)
        for ep in range(10):
            s0, s1 = ep * epoch_size, (ep + 1) * epoch_size
            ep_c0_sw[i, ep] = count_logical_z_failures(ez_sw[s0:s1], STATIC_LUT_Z[sx_sw[s0:s1]]) / float(epoch_size)
            ep_c2_sw[i, ep] = float(res_sw["C2_calibrated_v2"]["epochs"][ep]["ler"])

        res_st = _eval_paired_bundle(
            seed + 500, "S6_ST", "stationary", 0.004, 0.001, num_rounds, epoch_size, 256,
            net_v2, CalibrationEngine(readout_flip_prob=0.001), include_extra_arms=False, collect_epochs=False,
        )
        stat_adapt_rates.append(float(res_st["C2_calibrated_v2"]["adaptation_count"]) / 10.0)

    c0_curve = np.mean(ep_c0_sw, axis=0).tolist()
    c2_curve = np.mean(ep_c2_sw, axis=0).tolist()
    # Adapted burst epochs [5, 6] vs static
    adapted_stats = compute_paired_ler_ci_and_tests(
        np.mean(ep_c0_sw[:, 5:7], axis=1).tolist(),
        np.mean(ep_c2_sw[:, 5:7], axis=1).tolist(),
        num_bootstrap=5000,
        seed=2026,
    )
    post_recovery_c2 = float(np.mean(ep_c2_sw[:, 8:]))
    pre_switch_c2 = float(np.mean(ep_c2_sw[:, :4]))

    return {
        "n_trajectories": n_traj,
        "epoch_size": epoch_size,
        "c0_epoch_ler_curve": c0_curve,
        "c2_epoch_ler_curve": c2_curve,
        "adapted_burst_epochs_5_6": adapted_stats,
        "pre_switch_ler_c2": pre_switch_c2,
        "post_switch_recovery_ler_c2": post_recovery_c2,
        "recovery_gap_abs": abs(post_recovery_c2 - pre_switch_c2),
        "stationary_mean_action_switch_rate_per_epoch": float(np.mean(stat_adapt_rates)),
    }


def _plot_protocol_figures(
    power_res: Mapping[str, Any],
    s2_regimes: Mapping[str, Any],
    s4_res: Mapping[str, Any],
    s5_res: Mapping[str, Any],
    plots_dir: Path,
) -> None:
    """Render Figure 07 (S1 Power + S2 Confirmatory Multi-Method) and Figure 08 (S4 Recovery + S5 Matrix)."""
    apply_publication_style()
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Figure 07: S1 Prospective Power Curve & S2 Confirmatory Paired Reductions
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    curve = power_res["power_curve"]
    ns = [r["n_trajectories"] for r in curve]
    axes[0].plot(ns, [r["sesoi_all_endpoints_power"] * 100.0 for r in curve], "o-", lw=2.0, label="SESOI All-6 Joint Power")
    axes[0].plot(ns, [r["sesoi_min_endpoint_power"] * 100.0 for r in curve], "s--", lw=1.8, label="SESOI Worst-Endpoint Power")
    axes[0].plot(ns, [r["empirical_all_endpoints_power"] * 100.0 for r in curve], "^:", lw=1.8, label="Empirical-Effect Joint Power")
    axes[0].axhline(90.0, color="crimson", ls="--", lw=1.2, label="90% Target Power")
    axes[0].set_xlabel("Confirmatory Trajectories (N)")
    axes[0].set_ylabel("Holm-Bonferroni Power (%)")
    axes[0].set_title(f"S1 Prospective Power (SESOI={power_res['sesoi_abs_ler']:.3f})")
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=8)

    r_keys = list(s2_regimes.keys())
    y_pos = np.arange(len(r_keys))
    deltas = [s2_regimes[k]["mean_abs_ler_reduction"] * 100.0 for k in r_keys]
    ci_lo = [s2_regimes[k]["bca_95_ci_reduction"][0] * 100.0 for k in r_keys]
    ci_hi = [s2_regimes[k]["bca_95_ci_reduction"][1] * 100.0 for k in r_keys]
    yerr = [[max(0.0, d - lo) for d, lo in zip(deltas, ci_lo)], [max(0.0, hi - d) for d, hi in zip(deltas, ci_hi)]]
    axes[1].errorbar(deltas, y_pos, xerr=yerr, fmt="o", color="navy", capsize=4, lw=1.8)
    axes[1].axvline(0.0, color="black", ls=":", lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([k.replace("CONF_", "") for k in r_keys], fontsize=8)
    axes[1].set_xlabel("Absolute LER Reduction C0 - C2 (percentage points, BCa 95% CI)")
    axes[1].set_title("S2 Post-Freeze Confirmatory Efficacy")

    fig.tight_layout()
    save_pub_figure(fig, plots_dir, "fig07_s1_power_and_s2_sensitivity")

    # Figure 08: S4 Identifiable vs Nullspace Recovery & S5 Misspecification Heatmap
    fig2, axes2 = plt.subplots(1, 2, figsize=(12.6, 5.0))
    agg_p = s4_res["aggregate_parameters_21"]
    p_idx = np.arange(21)
    rmses = [p["rmse"] for p in agg_p]
    colors = ["#1f77b4" if p["identifiable"] else "#ff7f0e" for p in agg_p]
    axes2[0].bar(p_idx, rmses, color=colors)
    axes2[0].set_xlabel("Noise Parameter Index (0-8 single qubit, 9-20 pairs)")
    axes2[0].set_ylabel("Aggregate RMSE")
    axes2[0].set_title("S4 Per-Parameter RMSE (Blue=Identifiable, Orange=Gauge Null)")

    gens = list(s5_res["matrix"].keys())
    infs = list(s5_res["matrix"][gens[0]].keys())
    mat = np.array([[s5_res["matrix"][g][m]["mean_ler"] * 100.0 for m in infs] for g in gens], dtype=np.float64)
    im = axes2[1].imshow(mat, aspect="auto", cmap="YlOrRd")
    axes2[1].set_xticks(np.arange(len(infs)))
    axes2[1].set_xticklabels(["V2 Cal", "V2 NoCal", "V1 Marg", "Static B0"], rotation=20, ha="right", fontsize=8)
    axes2[1].set_yticks(np.arange(len(gens)))
    axes2[1].set_yticklabels([g.replace("_", " ") for g in gens], fontsize=8)
    axes2[1].set_title("S5 Crossed Misspecification Matrix (LER %)")
    for i in range(len(gens)):
        for j in range(len(infs)):
            axes2[1].text(j, i, f"{mat[i, j]:.2f}%", ha="center", va="center", color="black", fontsize=7.5)
    fig2.colorbar(im, ax=axes2[1], fraction=0.046, pad=0.04)

    fig2.tight_layout()
    save_pub_figure(fig2, plots_dir, "fig08_s4_parameter_recovery_and_s5_matrix")


def _evaluate_propositions(
    power_res: Mapping[str, Any],
    chosen_n: int,
    s2: Mapping[str, Any],
    s3: Mapping[str, Any],
    s4: Mapping[str, Any],
    s5: Mapping[str, Any],
    s6: Mapping[str, Any],
    s7: Mapping[str, Any],
    s8: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute honest pass/partial/fail verdicts for propositions P1..P7."""
    s2_all_sig = all(v["all_methods_directionally_consistent_and_sig"] and v["holm_adjusted_p_value"] < 0.05 for v in s2.values())
    s1_powered = (
        power_res["min_n_for_90pct_sesoi_min_power"] is not None
        and chosen_n >= int(power_res["min_n_for_90pct_sesoi_min_power"])
    )
    drift_ok = all(s2[k]["holm_adjusted_p_value"] < 0.05 for k in ("CONF_DRIFT", "CONF_SWITCH", "CONF_PERIODIC"))
    corr_ok = all(s2[k]["holm_adjusted_p_value"] < 0.05 for k in ("CONF_CORR", "CONF_READOUT", "CONF_HELDOUT_PAIRS"))
    s3_stat_eq = bool(s3["TOST_STATIONARY"]["equivalent"] and s3["TOST_ZERO_DRIFT"]["equivalent"])
    s4_ident_ok = bool(
        s4["aggregate_identifiable_rmse"] <= 0.035
        and s4["aggregate_identifiable_max_abs_bias"] <= 0.025
        and 0.70 <= s4["aggregate_identifiable_coverage"] <= 0.99
    )
    s5_robust = bool(s5["worst_case_degradation_v2_calibrated"] <= 0.005)
    s6_mech = bool(s6["adapted_burst_epochs_5_6"]["p_value_wilcoxon"] < 0.05 and s6["stationary_mean_action_switch_rate_per_epoch"] <= 0.50)
    s7_attr = all(s7[k]["architecture_V2_vs_V1"]["mean_delta_ler"] > 0.0 for k in ("CONF_CORR", "CONF_HELDOUT_PAIRS", "CONF_DRIFT"))
    s8_rep = all(v["both_batches_replicated_sig"] for v in s8.values())

    return {
        "P1_adaptive_decoding_improves_ler": {"passed": bool(s1_powered and s2_all_sig and s3_stat_eq), "s1_powered": s1_powered, "s2_all_sig": s2_all_sig, "s3_stationary_equivalent": s3_stat_eq},
        "P2_adaptation_under_nonstationary_drift": {"passed": bool(drift_ok and s6_mech), "drift_holm_sig": drift_ok, "temporal_mechanism_ok": s6_mech},
        "P3_noise_estimation_accuracy_and_calibration": {"passed": s4_ident_ok, "identifiable_rmse": s4["aggregate_identifiable_rmse"], "identifiable_coverage": s4["aggregate_identifiable_coverage"], "nullspace_rmse": s4["aggregate_nullspace_rmse"]},
        "P4_robustness_under_correlated_and_misspecified_noise": {"passed": bool(corr_ok and s5_robust), "corr_holm_sig": corr_ok, "worst_case_misspec_deg": s5["worst_case_degradation_v2_calibrated"]},
        "P5_dual_timescale_non_interference": {"passed": bool(s3["TOST_POST_CONVERGENCE_STABILITY"]["equivalent"] and s6_mech), "post_conv_equivalent": s3["TOST_POST_CONVERGENCE_STABILITY"]["equivalent"], "stationary_action_switch_rate": s6["stationary_mean_action_switch_rate_per_epoch"]},
        "P6_value_over_v1_and_static_components": {"passed": s7_attr},
        "P7_statistical_sensitivity_and_replication": {"passed": bool(s2_all_sig and s8_rep), "all_methods_agree": s2_all_sig, "all_batches_replicated": s8_rep},
    }


def _render_acceptance_report(summary: Mapping[str, Any]) -> str:
    """Render concise Markdown summary of the S1-S8 Statistical Acceptance Protocol."""
    s1 = summary["S1_power_analysis"]
    s2 = summary["S2_confirmatory_efficacy"]
    s3 = summary["S3_negative_controls_tost"]
    s4 = summary["S4_parameter_recovery"]
    s5 = summary["S5_misspecification_matrix"]
    s6 = summary["S6_temporal_mechanism"]
    s8 = summary["S8_independent_replication"]
    props = summary["proposition_scorecard"]

    lines = [
        "# AVID S1-S8 Statistical Publication Acceptance Report",
        "",
        f"- **Source Git SHA:** `{summary['provenance']['git_commit']}`",
        f"- **Confirmatory N per Condition:** `{summary['S1_chosen_confirmatory_n']}` (post-freeze disjoint seeds `>= {summary['provenance']['confirmatory_seed_start']}`)",
        f"- **Prospective Min N for 90% SESOI Power (delta={s1['sesoi_abs_ler']}):** `{s1['min_n_for_90pct_sesoi_min_power']}`",
        "",
        "## Scientific Proposition Scorecard (P1-P7)",
        "",
        "| Proposition | Verdict |",
        "| :--- | :---: |",
    ]
    for pk, pv in props.items():
        lines.append(f"| `{pk}` | **{'PASS' if pv['passed'] else 'FAIL'}** |")

    lines += [
        "",
        "## S2 Confirmatory Efficacy & Multi-Method Sensitivity (`C0` vs `C2`)",
        "",
        "| Regime | N | Mean ΔLER | Rel Red (%) | BCa 95% CI | Holm p | Sign-Flip p | GLMM p | LOO Reversals | Rep Batches (A/B) |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for rk, rv in s2.items():
        rep_ok = "PASS" if s8[rk]["both_batches_replicated_sig"] else "FAIL"
        ci = rv["bca_95_ci_reduction"]
        lines.append(
            f"| {rk} | {rv['n_trajectories']} | {rv['mean_abs_ler_reduction']:.5f} | +{rv['relative_reduction_pct']:.2f}% | "
            f"[{ci[0]:.5f}, {ci[1]:.5f}] | {rv['holm_adjusted_p_value']:.6f} | {rv['p_value_sign_flip_perm']:.6f} | "
            f"{rv['hierarchical_glmm']['p_value_glmm']:.6f} | {rv['leave_one_out']['direction_reversals']} | {rep_ok} |"
        )

    lines += [
        "",
        "## S3 TOST Equivalence & Negative Controls",
        "",
        "| Control | Margin δ | Mean Diff (T-C) | 90% CI | TOST p | Power | Status |",
        "| :--- | ---: | ---: | :--- | ---: | ---: | :--- |",
    ]
    for ck, cv in s3.items():
        ci90 = cv["ci90"]
        lines.append(
            f"| {ck} | ±{cv['margin_delta']:.4f} | {cv['mean_diff_t_minus_c']:+.5f} | [{ci90[0]:+.5f}, {ci90[1]:+.5f}] | "
            f"{cv['p_tost']:.4f} | {cv['power_to_detect_delta']:.3f} | **{cv['status']}** |"
        )

    lines += [
        "",
        "## S4 Per-Parameter Identifiability, S5 Robustness & S6 Mechanism",
        "",
        f"- **S4 Identifiable Parameters ({s4['identifiable_count']}/21, leverage >= {s4['identifiable_leverage_threshold']} + tol {s4.get('identifiable_leverage_tol', 0.0):.1e}; {s4.get('borderline_count', 0)} borderline at threshold):** "
        f"RMSE = `{s4['aggregate_identifiable_rmse']:.5f}`, Max |Bias| = `{s4['aggregate_identifiable_max_abs_bias']:.5f}`, "
        f"Mean 95% CI Coverage = `{s4['aggregate_identifiable_coverage']:.3f}`",
        f"- **S4 Gauge Nullspace Parameters ({s4['nullspace_count']}/21, non-identifiable):** "
        f"RMSE = `{s4['aggregate_nullspace_rmse']:.5f}` *(explicitly non-identifiable per Jacobian nullity)*",
        f"- **S4 Shot-Level Logical Calibration:** Brier = `{s4['aggregate_logical_calibration']['brier_score']:.5f}`, "
        f"Cal-in-Large = `{s4['aggregate_logical_calibration']['calibration_in_the_large']:+.5f}`, "
        f"Slope = `{s4['aggregate_logical_calibration']['calibration_slope']:.3f}`",
        f"- **S5 Worst-Case Cross-Matrix Degradation (Calibrated V2 vs Best Model):** `{s5['worst_case_degradation_v2_calibrated']:+.5f}`",
        f"- **S6 Temporal Mechanism (`abrupt_switch`):** Adapted burst epochs `5-6` p = `{s6['adapted_burst_epochs_5_6']['p_value_wilcoxon']:.6f}`, "
        f"post-switch recovery gap = `{s6['recovery_gap_abs']:.5f}`, stationary action switch rate/epoch = `{s6['stationary_mean_action_switch_rate_per_epoch']:.3f}`",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute S1-S8 Statistical Publication Acceptance Protocol.")
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--config", type=Path, default=RESEARCH_ROOT / "configs" / "statistical_publication_protocol.yaml")
    parser.add_argument("--dev-trials", type=Path, default=RESEARCH_ROOT / "results" / "raw" / "scientific_campaign_trials.jsonl")
    parser.add_argument("--results-dir", type=Path, default=RESEARCH_ROOT / "results")
    args = parser.parse_args()

    git_prov = collect_git_provenance(repo_root=REPO_ROOT, require_clean=bool(args.require_clean))
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    ckpt_path = REPO_ROOT / "checkpoints" / "v2" / "r2d2_v2_trained.bin"
    ckpt_sha = sha256_file(ckpt_path)
    net_v2, _ = load_r2d2_checkpoint_bin(ckpt_path, expected_version=2)

    power_res, seed_manifest, chosen_n = _run_s1_power_and_freeze(cfg, args.dev_trials, args.results_dir)
    s2_res, s7_res, s8_res = _run_s2_s7_s8_confirmatory(cfg, seed_manifest, net_v2)
    s3_res = _run_s3_negative_controls(cfg, net_v2, min(chosen_n, 48))
    s4_res = _run_s4_parameter_recovery(cfg)
    s5_res = _run_s5_misspecification_matrix(cfg, net_v2)
    s6_res = _run_s6_temporal_mechanism(cfg, net_v2)

    (args.results_dir / "json" / "s3_tost_equivalence.json").write_text(
        json.dumps(s3_res, indent=2) + "\n", encoding="utf-8"
    )
    (args.results_dir / "json" / "s4_per_parameter_recovery.json").write_text(
        json.dumps(s4_res, indent=2) + "\n", encoding="utf-8"
    )
    (args.results_dir / "json" / "s5_misspecification_matrix.json").write_text(
        json.dumps(s5_res, indent=2) + "\n", encoding="utf-8"
    )

    props = _evaluate_propositions(power_res, chosen_n, s2_res, s3_res, s4_res, s5_res, s6_res, s7_res, s8_res)
    summary = {
        "protocol_version": cfg["protocol_version"],
        "provenance": {
            "git_commit": git_prov["git_commit"],
            "working_tree_clean": bool(git_prov["working_tree_clean"]),
            "v2_checkpoint_sha256": ckpt_sha,
            "protocol_config_sha256": sha256_file(args.config),
            "confirmatory_seed_start": seed_manifest["confirmatory_seed_start"],
        },
        "S1_chosen_confirmatory_n": int(chosen_n),
        "S1_power_analysis": power_res,
        "S2_confirmatory_efficacy": s2_res,
        "S3_negative_controls_tost": s3_res,
        "S4_parameter_recovery": {k: v for k, v in s4_res.items() if k not in ("aggregate_parameters_21", "per_regime")},
        "S5_misspecification_matrix": s5_res,
        "S6_temporal_mechanism": s6_res,
        "S7_component_attribution": s7_res,
        "S8_independent_replication": s8_res,
        "proposition_scorecard": props,
        "all_propositions_passed": bool(all(v["passed"] for v in props.values())),
    }

    (args.results_dir / "json" / "s1_to_s8_protocol_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    rep_dir = args.results_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "AVID_Statistical_Acceptance_Report.md").write_text(
        _render_acceptance_report(summary), encoding="utf-8"
    )
    _plot_protocol_figures(power_res, s2_res, s4_res, s5_res, args.results_dir / "plots")

    print(
        f"[S1-S8 PROTOCOL] N_conf={chosen_n} all_propositions_passed={summary['all_propositions_passed']} "
        f"under Git SHA {git_prov['git_commit'][:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
