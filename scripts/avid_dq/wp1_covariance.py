#!/usr/bin/env python3
"""WP1: Statistical Covariance, X/Z Basis Dependency, Temporal Dynamics & Parameter Covariance.

Executes every WP1 requirement in AVID-DQ without predetermined model assumptions:
  - 1.1 Structural profile & dimensionality summary
  - 1.2 COV-01..COV-10 (Pearson/Phi, Spearman, Kendall, MI/KSG, Sample Cov, Partial Corr, Eigen, Cond, VIF, Ledoit-Wolf)
  - 1.3 X/Z within-basis & cross-basis covariance + scenario comparison + causal caveat
  - 1.4 TMP-01..TMP-07 (ACF, PACF, CCF, Ljung-Box, change-point, KPSS, Lagged MI + time-resolved burst/drift)
  - 1.5 21-D parameter covariance, bias/RMSE, FIM & Jacobian SVD (strictly separating theta_true vs theta_hat)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy import special, stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.provenance import write_json
from simulation.reference.code_model.css_code_builder import build_rotated_d3_code
from simulation.reference.noise_model.joint_dp_likelihood import CorrelatedNoiseModel

SCENARIOS = ("stationary", "correlated", "burst", "drifting")


def ledoit_wolf_shrinkage(X: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Analytic Ledoit-Wolf (2004) shrinkage estimator toward scaled identity matrix."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    n, p = Xc.shape
    if n <= 1:
        S = np.eye(p, dtype=np.float64)
        return S, 1.0, S
    sample = (Xc.T @ Xc) / float(n)
    mu = np.trace(sample) / float(p)
    target = mu * np.eye(p, dtype=np.float64)
    delta = float(np.sum((sample - target) ** 2)) / float(p)
    if delta <= 1e-18:
        return sample, 0.0, sample
    y = Xc ** 2
    phi_mat = (y.T @ y) / float(n) - sample ** 2
    phi_hat = float(np.sum(phi_mat)) / float(p * n)
    rho = max(0.0, min(1.0, phi_hat / delta))
    shrunk = (1.0 - rho) * sample + rho * target
    return shrunk, float(rho), sample


def discrete_mutual_info_matrix(B: np.ndarray) -> np.ndarray:
    """Pairwise discrete Shannon mutual information (nats) for binary columns B in {0,1}^{N x D}."""
    n, d = B.shape
    mi = np.zeros((d, d), dtype=np.float64)
    if n == 0:
        return mi
    B_u8 = (B > 0).astype(np.int64)
    p1 = np.mean(B_u8, axis=0)
    for i in range(d):
        for j in range(i, d):
            joint = np.bincount(2 * B_u8[:, i] + B_u8[:, j], minlength=4).astype(np.float64) / float(n)
            px = np.array([1.0 - p1[i], p1[i]])
            py = np.array([1.0 - p1[j], p1[j]])
            val = 0.0
            for a in (0, 1):
                for b in (0, 1):
                    pxy = joint[2 * a + b]
                    if pxy > 1e-15 and px[a] > 1e-15 and py[b] > 1e-15:
                        val += pxy * math.log(pxy / (px[a] * py[b]))
            mi[i, j] = max(0.0, val)
            mi[j, i] = mi[i, j]
    return mi


def ksg_mutual_info(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    """Kraskov, Stogbauer & Grassberger (2004) kNN mutual information estimator I(X; Y) in nats."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(x)
    if n <= k + 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rng = np.random.default_rng(2026)
    xj = x + rng.normal(0.0, 1e-10 * max(1.0, float(np.std(x))), size=n)
    yj = y + rng.normal(0.0, 1e-10 * max(1.0, float(np.std(y))), size=n)
    dx = np.abs(xj[:, None] - xj[None, :])
    dy = np.abs(yj[:, None] - yj[None, :])
    d_max = np.maximum(dx, dy)
    np.fill_diagonal(d_max, np.inf)
    eps = np.partition(d_max, k - 1, axis=1)[:, k - 1]
    nx = np.sum(dx < eps[:, None], axis=1) - 1
    ny = np.sum(dy < eps[:, None], axis=1) - 1
    nx = np.maximum(nx, 1)
    ny = np.maximum(ny, 1)
    mi = float(special.digamma(k) + special.digamma(n) - np.mean(special.digamma(nx + 1) + special.digamma(ny + 1)))
    return max(0.0, mi)


def compute_covariance_battery(X: np.ndarray, names: Sequence[str], is_binary: bool = False) -> Dict[str, Any]:
    """Compute COV-01 through COV-10 cleanly on design matrix X (N x p)."""
    n, p = X.shape
    Xc = X - np.mean(X, axis=0, keepdims=True)
    cov_sample = (Xc.T @ Xc) / float(max(1, n - 1))

    std = np.sqrt(np.maximum(np.diag(cov_sample), 1e-15))
    pearson = cov_sample / np.outer(std, std)
    np.fill_diagonal(pearson, 1.0)
    pearson = np.clip(pearson, -1.0, 1.0)

    sub = X if n <= 4096 else X[np.linspace(0, n - 1, 4096, dtype=int)]
    spearman = np.eye(p, dtype=np.float64)
    kendall = np.eye(p, dtype=np.float64)
    if np.all(np.std(sub, axis=0) > 1e-12):
        sp_res = stats.spearmanr(sub, axis=0)
        sp_raw = np.asarray(sp_res.statistic, dtype=np.float64)
        if p == 2 and sp_raw.ndim == 0:
            r_val = float(sp_raw)
            spearman = np.array([[1.0, r_val], [r_val, 1.0]], dtype=np.float64)
        elif sp_raw.ndim == 0:
            spearman = np.ones((p, p), dtype=np.float64)
        else:
            spearman = sp_raw
    else:
        for i in range(p):
            for j in range(i + 1, p):
                if np.std(sub[:, i]) > 1e-12 and np.std(sub[:, j]) > 1e-12:
                    r, _ = stats.spearmanr(sub[:, i], sub[:, j])
                    if np.isfinite(r):
                        spearman[i, j] = spearman[j, i] = float(r)

    ksub = sub if len(sub) <= 1024 else sub[np.linspace(0, len(sub) - 1, 1024, dtype=int)]
    for i in range(p):
        for j in range(i + 1, p):
            if np.std(ksub[:, i]) > 1e-12 and np.std(ksub[:, j]) > 1e-12:
                kt, _ = stats.kendalltau(ksub[:, i], ksub[:, j])
                if np.isfinite(kt):
                    kendall[i, j] = kendall[j, i] = float(kt)

    if is_binary:
        mi = discrete_mutual_info_matrix(X)
    else:
        mi = np.zeros((p, p), dtype=np.float64)
        top_idx = np.arange(min(p, 16))
        msub = X if n <= 512 else X[np.linspace(0, n - 1, 512, dtype=int)]
        for idx_i, i in enumerate(top_idx):
            for j in top_idx[idx_i:]:
                v = ksg_mutual_info(msub[:, i], msub[:, j], k=5) if i != j else 0.0
                mi[i, j] = mi[j, i] = v

    cov_lw, lw_rho, _ = ledoit_wolf_shrinkage(X)

    eig_s = np.sort(np.linalg.eigvalsh(cov_sample))[::-1]
    eig_lw = np.sort(np.linalg.eigvalsh(cov_lw))[::-1]
    cond_sample = float(eig_s[0] / max(eig_s[-1], 1e-15))
    cond_lw = float(eig_lw[0] / max(eig_lw[-1], 1e-15))

    ridge_base = cov_sample if eig_s[-1] > 1e-10 else cov_lw
    prec = np.linalg.pinv(ridge_base + 1e-8 * np.eye(p), rcond=1e-10)
    d_prec = np.sqrt(np.maximum(np.diag(prec), 1e-15))
    partial_corr = -prec / np.outer(d_prec, d_prec)
    np.fill_diagonal(partial_corr, 1.0)
    partial_corr = np.clip(partial_corr, -1.0, 1.0)

    corr_reg = pearson + 1e-8 * np.eye(p)
    vif = np.diag(np.linalg.pinv(corr_reg))

    off_diag = pearson[~np.eye(p, dtype=bool)]
    return {
        "n_samples": int(n),
        "n_features": int(p),
        "feature_names": list(names),
        "is_binary": bool(is_binary),
        "cov01_pearson_or_phi_max_abs_offdiag": float(np.max(np.abs(off_diag))) if len(off_diag) else 0.0,
        "cov01_matrix": np.round(pearson, 6).tolist(),
        "cov02_spearman_max_abs_offdiag": float(np.max(np.abs(spearman[~np.eye(p, dtype=bool)]))) if p > 1 else 0.0,
        "cov02_matrix": np.round(spearman, 6).tolist(),
        "cov03_kendall_max_abs_offdiag": float(np.max(np.abs(kendall[~np.eye(p, dtype=bool)]))) if p > 1 else 0.0,
        "cov03_matrix": np.round(kendall, 6).tolist(),
        "cov04_mi_max_offdiag_nats": float(np.max(mi[~np.eye(p, dtype=bool)])) if p > 1 else 0.0,
        "cov04_mi_matrix": np.round(mi, 6).tolist(),
        "cov05_sample_covariance_diag_mean": float(np.mean(np.diag(cov_sample))),
        "cov05_matrix": np.round(cov_sample, 8).tolist(),
        "cov06_partial_corr_max_abs_offdiag": float(np.max(np.abs(partial_corr[~np.eye(p, dtype=bool)]))) if p > 1 else 0.0,
        "cov06_partial_corr_matrix": np.round(partial_corr, 6).tolist(),
        "cov07_eigenvalues": [float(v) for v in eig_s],
        "cov07_lw_eigenvalues": [float(v) for v in eig_lw],
        "cov08_condition_number_sample": cond_sample,
        "cov08_condition_number_lw": cond_lw,
        "cov09_vif": [float(v) for v in vif],
        "cov09_vif_max": float(np.max(vif)),
        "cov10_ledoit_wolf_shrinkage": float(lw_rho),
        "cov10_lw_cov_matrix": np.round(cov_lw, 8).tolist(),
    }


def _write_matrix_csv(path: Path, mat: np.ndarray, names: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["feature"] + list(names))
        for nm, row in zip(names, mat):
            w.writerow([nm] + [round(float(v), 8) for v in row])


def acf_pacf_and_temporal_suite(series: np.ndarray, secondary: np.ndarray, max_lag: int = 12) -> Dict[str, Any]:
    """Run TMP-01..TMP-07 on a 1-D trajectory series."""
    x = np.asarray(series, dtype=np.float64)
    y = np.asarray(secondary, dtype=np.float64)
    n = len(x)
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.dot(xc, xc))
    lags = list(range(1, min(max_lag, max(2, n // 3)) + 1))

    acf = []
    ccf = []
    denom_xy = math.sqrt(max(1e-18, denom * float(np.dot(yc, yc))))
    for lag in lags:
        acf.append(float(np.dot(xc[:-lag], xc[lag:]) / max(1e-18, denom)))
        ccf.append(float(np.dot(xc[:-lag], yc[lag:]) / denom_xy))

    pacf = []
    for k in lags:
        r_vec = np.array([1.0] + acf[:k], dtype=np.float64)
        R = np.array([[r_vec[abs(i - j)] for j in range(k)] for i in range(k)], dtype=np.float64)
        phi_k = np.linalg.solve(R + 1e-9 * np.eye(k), r_vec[1:])
        pacf.append(float(phi_k[-1]))

    h_lb = min(10, len(acf))
    lb_q = float(n * (n + 2) * sum((acf[k] ** 2) / float(n - (k + 1)) for k in range(h_lb))) if h_lb > 0 else 0.0
    lb_p = float(stats.chi2.sf(lb_q, df=max(1, h_lb)))

    min_seg = max(2, n // 8)
    best_single = (float("inf"), -1)
    for t1 in range(min_seg, n - min_seg + 1):
        s1, s2 = x[:t1], x[t1:]
        sse = float(np.sum((s1 - np.mean(s1)) ** 2) + np.sum((s2 - np.mean(s2)) ** 2))
        if sse < best_single[0]:
            best_single = (sse, t1)
    sse_full = float(np.sum(xc ** 2))
    bic_improvement = sse_full - best_single[0]

    best_two = (float("inf"), -1, -1)
    if n >= 3 * min_seg:
        for t1 in range(min_seg, n - 2 * min_seg + 1):
            sse1 = float(np.sum((x[:t1] - np.mean(x[:t1])) ** 2))
            for t2 in range(t1 + min_seg, n - min_seg + 1):
                s2, s3 = x[t1:t2], x[t2:]
                sse = sse1 + float(np.sum((s2 - np.mean(s2)) ** 2) + np.sum((s3 - np.mean(s3)) ** 2))
                if sse < best_two[0]:
                    best_two = (sse, t1, t2)

    e = xc
    S = np.cumsum(e)
    l_nw = max(1, int(4.0 * (n / 100.0) ** 0.25))
    s2 = float(np.mean(e ** 2))
    for l in range(1, min(l_nw + 1, n - 1)):
        w = 1.0 - float(l) / float(l_nw + 1)
        s2 += 2.0 * w * float(np.sum(e[:-l] * e[l:]) / float(n))
    kpss_stat = float(np.sum(S ** 2) / (float(n ** 2) * max(1e-12, s2)))

    lagged_mi = [ksg_mutual_info(x[:-lag], x[lag:], k=min(4, max(2, (n - lag) // 4))) for lag in lags[: min(6, len(lags))]]

    return {
        "lags": lags,
        "tmp01_acf": [round(float(v), 6) for v in acf],
        "tmp02_pacf": [round(float(v), 6) for v in pacf],
        "tmp03_ccf_xy": [round(float(v), 6) for v in ccf],
        "tmp04_ljung_box_q": float(lb_q),
        "tmp04_ljung_box_p": float(lb_p),
        "tmp05_sse_full": float(sse_full),
        "tmp05_best_1cp": {"index": int(best_single[1]), "sse": float(best_single[0]), "sse_drop": float(bic_improvement)},
        "tmp05_best_2cp": {"t1": int(best_two[1]), "t2": int(best_two[2]), "sse": float(best_two[0])},
        "tmp06_kpss_level_stat": float(kpss_stat),
        "tmp06_kpss_stationary_at_05": bool(kpss_stat < 0.463),
        "tmp07_lagged_mi_nats": [round(float(v), 6) for v in lagged_mi],
    }


def run_wp1(main_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Execute complete WP1 statistical covariance suite against `dataset/main`."""
    results_dir = out_dir / "results"
    plots_dir = out_dir / "plots"
    logs_dir = out_dir / "logs"
    for d in (results_dir, plots_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    log_lines: List[str] = ["[WP1] Starting Statistical Covariance & Dependency Analysis"]
    sha_manifest = json.loads((main_dir / "dataset_sha256.json").read_text(encoding="utf-8"))

    sx_all: List[int] = []
    sz_all: List[int] = []
    valid_all: List[int] = []
    cal_all: List[int] = []
    scen_shot: List[str] = []
    ambig_count = 0
    invalid_x_count = 0
    invalid_z_count = 0
    scen_shot_counts: Dict[str, int] = {s: 0 for s in SCENARIOS}
    part_shot_counts: Dict[str, int] = {}

    with open(main_dir / "avid_dq_inputs_shots.csv", "r", encoding="utf-8") as f_in:
        for row in csv.DictReader(f_in):
            sx = int(row["s_x"])
            sz = int(row["s_z"])
            vx = int(row["valid_x"])
            vz = int(row["valid_z"])
            cal = int(row["calibration_flag"])
            sc = row["noise_scenario"]
            pt = row["partition"]
            sx_all.append(sx)
            sz_all.append(sz)
            valid_all.append(1 if (vx and vz) else 0)
            cal_all.append(cal)
            scen_shot.append(sc)
            scen_shot_counts[sc] = scen_shot_counts.get(sc, 0) + 1
            part_shot_counts[pt] = part_shot_counts.get(pt, 0) + 1
            if not vx:
                invalid_x_count += 1
            if not vz:
                invalid_z_count += 1

    with open(main_dir / "avid_dq_truth_targets.csv", "r", encoding="utf-8") as f_tr:
        for row in csv.DictReader(f_tr):
            ambig_count += int(row["is_ambiguous_syndrome_z"])

    epochs_in = [json.loads(line) for line in (main_dir / "avid_dq_epochs_inputs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    epochs_tr = [json.loads(line) for line in (main_dir / "avid_dq_true_theta_epochs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    traj_rows = list(csv.DictReader((main_dir / "avid_dq_trajectories.csv").open(encoding="utf-8")))

    # 1.1 Structural Profile
    n_shots = len(sx_all)
    structural_profile = {
        "total_records": int(n_shots),
        "total_records_shots": int(n_shots),
        "total_epochs": int(len(epochs_in)),
        "total_records_epochs": int(len(epochs_in)),
        "independent_trajectories": int(len(traj_rows)),
        "syndrome_rounds_per_trajectory": sorted({int(r["num_rounds"]) for r in traj_rows}),
        "input_feature_dimensions": {"shot_syndrome_bits": 8, "epoch_obs_v2": 82, "estimator_theta_hat": 21},
        "target_dimensions": {"logical_z_binary": 2, "joint_xz_logical": 4, "ref_correction_qubits": 9},
        "number_of_noise_scenarios": len(SCENARIOS),
        "number_of_logical_classes": {"per_basis": 2, "joint_xz": 4},
        "valid_observations": int(sum(valid_all)),
        "invalid_observations_x": int(invalid_x_count),
        "invalid_observations_z": int(invalid_z_count),
        "ambiguous_syndrome_records": int(ambig_count),
        "calibration_labelled_records": int(sum(cal_all)),
        "missing_records": 0,
        "samples_per_noise_scenario": scen_shot_counts,
        "samples_per_partition": part_shot_counts,
    }
    write_json(results_dir / "structural_profile.json", structural_profile)
    log_lines.append(f"[WP1 1.1] Structural profile: {n_shots} shots across {len(traj_rows)} trajectories ({len(epochs_in)} epochs)")

    # 1.2 Covariance & correlation batteries (binary 8-D + continuous 82-D)
    sx_np = np.asarray(sx_all, dtype=np.int32)
    sz_np = np.asarray(sz_all, dtype=np.int32)
    B8 = np.column_stack([((sx_np >> b) & 1) for b in range(4)] + [((sz_np >> b) & 1) for b in range(4)]).astype(np.float64)
    b8_names = [f"sX_{b}" for b in range(4)] + [f"sZ_{b}" for b in range(4)]
    binary_cov = compute_covariance_battery(B8, b8_names, is_binary=True)

    obs_mat = np.array([e["obs_82"] for e in epochs_in], dtype=np.float64)
    obs_names = [f"obs_{i:02d}" for i in range(82)]
    obs82_cov = compute_covariance_battery(obs_mat, obs_names, is_binary=False)

    # Export every exact required WP1 matrix CSV
    _write_matrix_csv(results_dir / "pearson_corr_matrix.csv", np.array(binary_cov["cov01_matrix"]), b8_names)
    _write_matrix_csv(results_dir / "spearman_corr_matrix.csv", np.array(binary_cov["cov02_matrix"]), b8_names)
    _write_matrix_csv(results_dir / "kendall_corr_matrix.csv", np.array(binary_cov["cov03_matrix"]), b8_names)
    _write_matrix_csv(results_dir / "mutual_information_matrix.csv", np.array(binary_cov["cov04_mi_matrix"]), b8_names)
    _write_matrix_csv(results_dir / "covariance_matrix.csv", np.array(obs82_cov["cov05_matrix"]), obs_names)
    _write_matrix_csv(results_dir / "partial_corr_matrix.csv", np.array(binary_cov["cov06_partial_corr_matrix"]), b8_names)
    _write_matrix_csv(results_dir / "ledoit_wolf_cov.csv", np.array(obs82_cov["cov10_lw_cov_matrix"]), obs_names)

    with open(results_dir / "eigen_spectrum.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["component_idx", "obs82_sample_eig", "obs82_lw_eig", "binary8_sample_eig"])
        b8_eigs = binary_cov["cov07_eigenvalues"]
        for k, (es, elw) in enumerate(zip(obs82_cov["cov07_eigenvalues"], obs82_cov["cov07_lw_eigenvalues"])):
            w.writerow([k, round(es, 10), round(elw, 10), round(b8_eigs[k], 10) if k < len(b8_eigs) else ""])

    with open(results_dir / "vif_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["feature_space", "feature_idx", "feature_name", "vif"])
        for i, (nm, v) in enumerate(zip(b8_names, binary_cov["cov09_vif"])):
            w.writerow(["binary_8", i, nm, round(float(v), 6)])
        for i, (nm, v) in enumerate(zip(obs_names, obs82_cov["cov09_vif"])):
            w.writerow(["obs_82", i, nm, round(float(v), 6)])

    log_lines.append(
        f"[WP1 1.2] Binary cond={binary_cov['cov08_condition_number_sample']:.2f}, "
        f"Obs82 sample cond={obs82_cov['cov08_condition_number_sample']:.2e} -> LW cond={obs82_cov['cov08_condition_number_lw']:.2f} (rho={obs82_cov['cov10_ledoit_wolf_shrinkage']:.4f})"
    )

    # 1.3 X/Z syndrome dependency per scenario
    xz_by_scenario: Dict[str, Any] = {}
    scen_np = np.asarray(scen_shot)
    for sc in SCENARIOS:
        mask = (scen_np == sc) & (np.asarray(valid_all) == 1)
        B_sc = B8[mask]
        Xc = B_sc - np.mean(B_sc, axis=0, keepdims=True)
        cov_sc = (Xc.T @ Xc) / float(max(1, len(B_sc) - 1))
        std_sc = np.sqrt(np.maximum(np.diag(cov_sc), 1e-12))
        phi_sc = cov_sc / np.outer(std_sc, std_sc)
        mi_sc = discrete_mutual_info_matrix(B_sc)
        within_x = cov_sc[:4, :4]
        within_z = cov_sc[4:, 4:]
        cross_xz = cov_sc[:4, 4:]
        cross_phi = phi_sc[:4, 4:]
        cross_mi = mi_sc[:4, 4:]
        xz_by_scenario[sc] = {
            "n_valid_shots": int(len(B_sc)),
            "within_x_cov_max_abs_offdiag": float(np.max(np.abs(within_x[~np.eye(4, dtype=bool)]))),
            "within_z_cov_max_abs_offdiag": float(np.max(np.abs(within_z[~np.eye(4, dtype=bool)]))),
            "within_x_phi_max_offdiag": float(np.max(np.abs(phi_sc[:4, :4][~np.eye(4, dtype=bool)]))),
            "within_z_phi_max_offdiag": float(np.max(np.abs(phi_sc[4:, 4:][~np.eye(4, dtype=bool)]))),
            "cross_xz_cov_max_abs": float(np.max(np.abs(cross_xz))),
            "cross_xz_phi_max_abs": float(np.max(np.abs(cross_phi))),
            "cross_xz_mi_max_nats": float(np.max(cross_mi)),
            "cross_xz_cov_matrix": np.round(cross_xz, 6).tolist(),
            "within_x_cov_matrix": np.round(within_x, 6).tolist(),
            "within_z_cov_matrix": np.round(within_z, 6).tolist(),
            "interpretation_note": (
                "Nonzero cross-basis phi/MI can arise from shared multi-basis noise dynamics (burst/drift gates, readout flips, geometry) and does not prove physical X/Z qubit crosstalk."
            ),
        }

    # 1.4 Temporal covariance (ACF, PACF, CCF, Ljung-Box, Changepoint, KPSS, Lagged MI)
    ep_by_scen: Dict[str, Dict[str, List[Dict[str, Any]]]] = {s: {} for s in SCENARIOS}
    for ep in epochs_in:
        ep_by_scen[ep["noise_scenario"]].setdefault(ep["trajectory_id"], []).append(ep)

    temporal_by_scenario: Dict[str, Any] = {}
    burst_drift_time_profile: Dict[str, List[Dict[str, Any]]] = {}
    acf_rows: List[List[Any]] = []
    ccf_rows: List[List[Any]] = []

    for sc in SCENARIOS:
        trajs_sc = ep_by_scen[sc]
        n_ep = max(len(v) for v in trajs_sc.values())
        dens_x_mat = np.array([[e["obs_82"][74] for e in sorted(v, key=lambda d: d["epoch_id"])] for v in trajs_sc.values()])
        dens_z_mat = np.array([[e["obs_82"][75] for e in sorted(v, key=lambda d: d["epoch_id"])] for v in trajs_sc.values()])
        mean_curve_x = np.mean(dens_x_mat, axis=0)
        mean_curve_z = np.mean(dens_z_mat, axis=0)
        t_suite = acf_pacf_and_temporal_suite(mean_curve_x, mean_curve_z, max_lag=6)
        lb_rejects = 0
        lag1_vals = []
        for row_x, row_z in zip(dens_x_mat, dens_z_mat):
            ts = acf_pacf_and_temporal_suite(row_x, row_z, max_lag=5)
            lag1_vals.append(ts["tmp01_acf"][0])
            if ts["tmp04_ljung_box_p"] < 0.05:
                lb_rejects += 1

        for idx_l, lag in enumerate(t_suite["lags"]):
            l_mi = t_suite["tmp07_lagged_mi_nats"][idx_l] if idx_l < len(t_suite["tmp07_lagged_mi_nats"]) else 0.0
            acf_rows.append([
                sc, lag, t_suite["tmp01_acf"][idx_l], t_suite["tmp02_pacf"][idx_l], l_mi,
                round(t_suite["tmp04_ljung_box_q"], 6), round(t_suite["tmp04_ljung_box_p"], 6),
                round(t_suite["tmp06_kpss_level_stat"], 6), bool(t_suite["tmp06_kpss_stationary_at_05"]),
            ])
            ccf_rows.append([sc, lag, t_suite["tmp03_ccf_xy"][idx_l]])

        temporal_by_scenario[sc] = {
            **t_suite,
            "per_trajectory_lag1_acf_mean": float(np.mean(lag1_vals)),
            "per_trajectory_ljung_box_p_lt_05_frac": float(lb_rejects) / float(max(1, len(trajs_sc))),
            "epoch_mean_syndrome_density_x": [round(float(v), 6) for v in mean_curve_x],
            "epoch_std_syndrome_density_x": [round(float(v), 6) for v in np.std(dens_x_mat, axis=0)],
        }
        if sc in ("burst", "drifting"):
            prof = []
            for e_idx in range(n_ep):
                ep_rows = np.array([e["obs_82"][42:58] for t_list in trajs_sc.values() for e in t_list if e["epoch_id"] == e_idx])
                cov_e = np.cov(ep_rows, rowvar=False) if len(ep_rows) > 1 else np.zeros((16, 16))
                prof.append({
                    "epoch_id": int(e_idx),
                    "mean_syndrome_density_x": float(mean_curve_x[e_idx]),
                    "hist_trace_variance": float(np.trace(cov_e)),
                })
            burst_drift_time_profile[sc] = prof

    with open(results_dir / "temporal_acf_pacf.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["scenario", "lag", "acf", "pacf", "lagged_mi_nats", "ljung_box_q", "ljung_box_p", "kpss_stat", "kpss_stationary_05"])
        w.writerows(acf_rows)

    with open(results_dir / "temporal_ccf_xz.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["scenario", "lag", "ccf_x_to_z"])
        w.writerows(ccf_rows)

    # 1.5 21-D Noise Parameter Covariance (theta_true vs theta_hat separated)
    est_thetas = np.array([e["est_theta_z_21"] for e in epochs_in], dtype=np.float64)
    true_thetas = np.array([e["true_theta_z_21"] for e in epochs_tr], dtype=np.float64)
    residuals = est_thetas - true_thetas
    cov_hat = np.cov(est_thetas, rowvar=False)
    std_hat = np.sqrt(np.maximum(np.diag(cov_hat), 1e-15))
    corr_hat = np.clip(cov_hat / np.outer(std_hat, std_hat), -1.0, 1.0)

    traj_ids_ep = np.asarray([e["trajectory_id"] for e in epochs_in])
    unique_tids = sorted(set(traj_ids_ep))
    traj_bias = np.array([np.mean(residuals[traj_ids_ep == tid], axis=0) for tid in unique_tids])
    traj_rmse = np.array([np.sqrt(np.mean(residuals[traj_ids_ep == tid] ** 2, axis=0)) for tid in unique_tids])
    rng = np.random.default_rng(2026)
    boot_means = np.zeros((2000, 21), dtype=np.float64)
    for b in range(2000):
        idx = rng.integers(0, len(unique_tids), size=len(unique_tids))
        boot_means[b] = np.mean(traj_bias[idx], axis=0)
    ci_lo = np.percentile(boot_means, 2.5, axis=0)
    ci_hi = np.percentile(boot_means, 97.5, axis=0)

    code = build_rotated_d3_code()
    dp_model = CorrelatedNoiseModel(code=code, basis="X", include_measurement_faults=False)
    theta_ref = np.mean(true_thetas, axis=0)
    dist_ref, jac_ref = dp_model.distribution_and_jacobian(theta_ref)
    _, svd_jac, _ = np.linalg.svd(jac_ref, full_matrices=False)
    fim = jac_ref.T @ ((1.0 / np.maximum(dist_ref, 1e-12))[:, None] * jac_ref)
    fim_eig = np.sort(np.linalg.eigvalsh(fim))[::-1]

    param_cov_summary = {
        "n_epochs": int(len(est_thetas)),
        "param_dim": 21,
        "true_theta_covariance_trace": float(np.trace(np.cov(true_thetas, rowvar=False))),
        "est_theta_covariance_trace": float(np.trace(cov_hat)),
        "est_theta_corr_matrix": np.round(corr_hat, 6).tolist(),
        "mean_bias_21": [round(float(x), 6) for x in np.mean(traj_bias, axis=0)],
        "mean_rmse_21": [round(float(x), 6) for x in np.mean(traj_rmse, axis=0)],
        "bias_boot_ci95_low_21": [round(float(x), 6) for x in ci_lo],
        "bias_boot_ci95_high_21": [round(float(x), 6) for x in ci_hi],
        "jacobian_singular_values": [float(v) for v in svd_jac],
        "jacobian_rank_gt_1e8": int(np.sum(svd_jac > 1e-8)),
        "fim_eigenvalues": [float(v) for v in fim_eig],
        "fim_rank_gt_1e8": int(np.sum(fim_eig > 1e-8)),
        "fim_condition_number_unreg": float(fim_eig[0] / max(fim_eig[-1], 1e-15)),
    }
    write_json(results_dir / "fisher_information_summary.json", {
        "jacobian_rank_gt_1e8": param_cov_summary["jacobian_rank_gt_1e8"],
        "fim_rank_gt_1e8": param_cov_summary["fim_rank_gt_1e8"],
        "fim_condition_number_unreg": param_cov_summary["fim_condition_number_unreg"],
        "jacobian_singular_values": param_cov_summary["jacobian_singular_values"],
        "fim_eigenvalues": param_cov_summary["fim_eigenvalues"],
    })

    with open(results_dir / "parameter_diagnostics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["param_idx", "param_name", "mean_bias", "mean_rmse", "ci95_lo", "ci95_hi", "fim_eigenvalue"])
        for k in range(21):
            w.writerow([
                k,
                dp_model.events[k].name,
                param_cov_summary["mean_bias_21"][k],
                param_cov_summary["mean_rmse_21"][k],
                param_cov_summary["bias_boot_ci95_low_21"][k],
                param_cov_summary["bias_boot_ci95_high_21"][k],
                round(param_cov_summary["fim_eigenvalues"][k], 8),
            ])

    log_lines.append(
        f"[WP1 1.5] Parameter Jacobian rank={param_cov_summary['jacobian_rank_gt_1e8']}/21, "
        f"mean RMSE={float(np.mean(traj_rmse)):.5f}"
    )

    wp1_summary = {
        "git_commit": sha_manifest.get("git_commit", "unknown"),
        "dataset_version": sha_manifest.get("dataset_version"),
        "structural_profile": structural_profile,
        "binary_syndrome_cov": binary_cov,
        "epoch_obs82_cov": obs82_cov,
        "xz_dependency_by_scenario": xz_by_scenario,
        "temporal_by_scenario": temporal_by_scenario,
        "burst_drift_time_profile": burst_drift_time_profile,
        "parameter_covariance": param_cov_summary,
    }
    write_json(results_dir / "wp1_covariance_summary.json", wp1_summary)

    # Render all 7 required 300-DPI WP1 plots cleanly
    # 1. pearson_spearman_kendall_heatmaps.png
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
    for ax, mat, ttl in zip(
        axes,
        (binary_cov["cov01_matrix"], binary_cov["cov02_matrix"], binary_cov["cov03_matrix"]),
        ("COV-01: Pearson/Phi", "COV-02: Spearman", "COV-03: Kendall Tau"),
    ):
        im = ax.imshow(np.array(mat), vmin=-0.35, vmax=1.0, cmap="RdBu_r")
        ax.set_xticks(range(8)); ax.set_xticklabels(b8_names, rotation=45, fontsize=8)
        ax.set_yticks(range(8)); ax.set_yticklabels(b8_names, fontsize=8)
        ax.set_title(f"WP1 ({ttl})")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(plots_dir / "pearson_spearman_kendall_heatmaps.png", dpi=300)
    plt.close(fig)

    # 2. mutual_information_heatmap.png
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    im = ax.imshow(np.array(binary_cov["cov04_mi_matrix"]), vmin=0.0, cmap="viridis")
    ax.set_xticks(range(8)); ax.set_xticklabels(b8_names, rotation=45, fontsize=8)
    ax.set_yticks(range(8)); ax.set_yticklabels(b8_names, fontsize=8)
    ax.set_title("WP1 (COV-04): Discrete Binary Mutual Information (nats)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(plots_dir / "mutual_information_heatmap.png", dpi=300)
    plt.close(fig)

    # 3. covariance_eigen_spectrum.png
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    eigs_s = np.maximum(np.array(obs82_cov["cov07_eigenvalues"]), 1e-12)
    eigs_lw = np.maximum(np.array(obs82_cov["cov07_lw_eigenvalues"]), 1e-12)
    ax.semilogy(range(1, len(eigs_s) + 1), eigs_s, "-o", markersize=2.5, label="Sample Covariance")
    ax.semilogy(range(1, len(eigs_lw) + 1), eigs_lw, "--s", markersize=2.5, label=f"Ledoit-Wolf (rho={obs82_cov['cov10_ledoit_wolf_shrinkage']:.3f})")
    ax.set_title("WP1 (COV-07/10): Obs-82 Eigenspectrum & Shrinkage")
    ax.set_xlabel("Eigenmode Index"); ax.set_ylabel("Eigenvalue (log10)")
    ax.legend(frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "covariance_eigen_spectrum.png", dpi=300)
    plt.close(fig)

    # 4. temporal_acf_pacf.png
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=300)
    for s, col in zip(SCENARIOS, ("#4c566a", "#2a9d8f", "#e76f51", "#2e86ab")):
        lags_s = temporal_by_scenario[s]["lags"]
        axes[0].plot(lags_s, temporal_by_scenario[s]["tmp01_acf"], "-o", markersize=4, label=s, color=col)
        axes[1].plot(lags_s, temporal_by_scenario[s]["tmp02_pacf"], "-s", markersize=4, label=s, color=col)
    axes[0].set_title("WP1 (TMP-01): Epoch Syndrome Density ACF"); axes[0].set_xlabel("Lag (epochs)"); axes[0].set_ylabel("ACF"); axes[0].legend(frameon=False); axes[0].grid(alpha=0.3)
    axes[1].set_title("WP1 (TMP-02): Partial Autocorrelation (PACF)"); axes[1].set_xlabel("Lag (epochs)"); axes[1].set_ylabel("PACF"); axes[1].legend(frameon=False); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "temporal_acf_pacf.png", dpi=300)
    plt.close(fig)

    # 5. xz_cross_correlation.png
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=300)
    x_pos = np.arange(len(SCENARIOS))
    axes[0].bar(x_pos - 0.25, [xz_by_scenario[s]["within_x_phi_max_offdiag"] for s in SCENARIOS], width=0.25, label="Within-X max|phi|", color="#264653")
    axes[0].bar(x_pos, [xz_by_scenario[s]["within_z_phi_max_offdiag"] for s in SCENARIOS], width=0.25, label="Within-Z max|phi|", color="#2a9d8f")
    axes[0].bar(x_pos + 0.25, [xz_by_scenario[s]["cross_xz_phi_max_abs"] for s in SCENARIOS], width=0.25, label="Cross-X/Z max|phi|", color="#e76f51")
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels([s.title() for s in SCENARIOS])
    axes[0].set_ylabel("Max |phi|"); axes[0].set_title("WP1 (1.3): X/Z Dependency by Scenario")
    axes[0].legend(frameon=False, fontsize=8); axes[0].grid(axis="y", alpha=0.3)
    for s, col in zip(SCENARIOS, ("#4c566a", "#2a9d8f", "#e76f51", "#2e86ab")):
        axes[1].plot(temporal_by_scenario[s]["lags"], temporal_by_scenario[s]["tmp03_ccf_xy"], "-o", markersize=4, label=s, color=col)
    axes[1].set_title("WP1 (TMP-03): X/Z Lagged Cross-Correlation (CCF)")
    axes[1].set_xlabel("Lag (epochs)"); axes[1].set_ylabel("CCF"); axes[1].legend(frameon=False); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "xz_cross_correlation.png", dpi=300)
    plt.close(fig)

    # 6. parameter_posterior_correlations.png
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    im = ax.imshow(corr_hat, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    ax.set_title("WP1 (1.5): 21-D Parameter Estimator Corr(theta_hat)")
    ax.set_xlabel("Parameter Index (0..20)"); ax.set_ylabel("Parameter Index (0..20)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(plots_dir / "parameter_posterior_correlations.png", dpi=300)
    plt.close(fig)

    # 7. fim_spectrum_and_vif.png
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=300)
    axes[0].semilogy(range(1, len(svd_jac) + 1), np.maximum(svd_jac, 1e-12), "-o", markersize=4, label="Jacobian Singular Values")
    axes[0].semilogy(range(1, len(fim_eig) + 1), np.maximum(fim_eig, 1e-12), "-s", markersize=4, label="FIM Eigenvalues")
    axes[0].set_title("WP1 (1.5): 16x21 Jacobian SVD & FIM Spectrum")
    axes[0].set_xlabel("Mode Index"); axes[0].set_ylabel("Magnitude (log10)"); axes[0].legend(frameon=False); axes[0].grid(alpha=0.3)
    axes[1].bar(range(8), binary_cov["cov09_vif"], color="#2a9d8f")
    axes[1].set_xticks(range(8)); axes[1].set_xticklabels(b8_names, rotation=35, fontsize=8)
    axes[1].set_ylabel("VIF"); axes[1].set_title("WP1 (COV-09): Binary Syndrome VIF"); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "fim_spectrum_and_vif.png", dpi=300)
    plt.close(fig)

    # Write WP1_REPORT.md
    wp1_md = [
        "# WP1 Report: Dataset Structural Profile & Statistical Covariance",
        "",
        f"- **Dataset Version:** `{sha_manifest.get('dataset_version')}` | **Git Commit:** `{sha_manifest.get('git_commit')}`",
        f"- **Total Shot Records:** `{n_shots}` across `{len(traj_rows)}` trajectories (`{len(epochs_in)}` epochs)",
        f"- **Obs-82 Conditioning:** Sample `cond = {obs82_cov['cov08_condition_number_sample']:.2e}`, Ledoit-Wolf shrinkage `rho = {obs82_cov['cov10_ledoit_wolf_shrinkage']:.4f}` reduces `cond` to `{obs82_cov['cov08_condition_number_lw']:.2f}` [R1].",
        f"- **Parameter Rank & RMSE:** Jacobian rank `= {param_cov_summary['jacobian_rank_gt_1e8']}/21`, mean estimator RMSE `= {float(np.mean(traj_rmse)):.5f}`.",
        "- **Causal Caveat:** Nonzero cross-basis `X/Z` phi/MI reflects shared temporal/readout gating and does not prove physical `X/Z` qubit crosstalk.",
        "",
        "## Generated Artifacts",
        "- Matrices: `results/pearson_corr_matrix.csv`, `spearman_corr_matrix.csv`, `kendall_corr_matrix.csv`, `mutual_information_matrix.csv`, `covariance_matrix.csv`, `partial_corr_matrix.csv`, `ledoit_wolf_cov.csv`, `eigen_spectrum.csv`, `vif_summary.csv`",
        "- Temporal & Parameters: `results/temporal_acf_pacf.csv`, `temporal_ccf_xz.csv`, `parameter_diagnostics.csv`, `fisher_information_summary.json`",
        "- Plots: 7 high-resolution (`300 DPI`) PNG figures in `plots/`",
    ]
    (out_dir / "WP1_REPORT.md").write_text("\n".join(wp1_md) + "\n", encoding="utf-8")

    log_lines.append("[WP1] Completed all covariance tables, X/Z tests, temporal diagnostics, WP1_REPORT.md, and 7 plots.")
    (logs_dir / "wp1_covariance.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return wp1_summary
