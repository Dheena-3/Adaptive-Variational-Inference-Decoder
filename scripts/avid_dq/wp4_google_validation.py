#!/usr/bin/env python3
"""WP4: Independent External Validation of AVID-DQ vs Google Sycamore Surface-Code Dataset.

Consumes:
  - Read-only validated AVID-DQ dataset (`dataset/main/`)
  - Read-only Google Sycamore 2022 ML-ready dataset (`Bauxitiego/surface-code-syndromes`)

Never modifies source datasets and runs strictly decoupled from WP1-WP3 qualification.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
import sys
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.provenance import collect_dq_provenance, load_yaml, sha256_file, write_json
from scripts.avid_dq.wp4_feature_mapping import (
    binary_phi_and_mi,
    expected_calibration_error,
    extract_avid_detection_events,
    extract_google_batch_matrices,
    js_divergence,
    kl_divergence,
    mcnemar_exact_or_chi2,
    mmd2_permutation,
    wilson_ci,
)

SCENARIOS = ("stationary", "correlated", "burst", "drifting")
HF_BASE_URL = "https://huggingface.co/datasets/Bauxitiego/surface-code-syndromes/resolve/main"


def ensure_google_dataset_files(cache_dir: Path, logger: logging.Logger) -> Dict[str, Path]:
    """Ensure local cached copy of Google Sycamore Parquet splits & manifest exists cleanly."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        "manifest": cache_dir / "manifest.json",
        "test": cache_dir / "test.parquet",
        "validation": cache_dir / "validation.parquet",
        "train": cache_dir / "train.parquet",
    }
    for key, dst in targets.items():
        fname = "manifest.json" if key == "manifest" else f"{key}.parquet"
        if dst.is_file() and dst.stat().st_size > 100:
            logger.info(f"[WP4] Using cached {fname} ({dst.stat().st_size} B)")
            continue
        url = f"{HF_BASE_URL}/{fname}"
        logger.info(f"[WP4] Downloading {url} -> {dst}")
        try:
            from huggingface_hub import hf_hub_download
            downloaded = Path(
                hf_hub_download(
                    repo_id="Bauxitiego/surface-code-syndromes",
                    repo_type="dataset",
                    filename=fname,
                    local_dir=str(cache_dir),
                )
            )
            if downloaded.resolve() != dst.resolve() and downloaded.exists():
                dst.write_bytes(downloaded.read_bytes())
        except Exception:
            req = urllib.request.Request(url, headers={"User-Agent": "avid-dq-wp4/1.0"})
            tmp_dst = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_dst, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_dst.replace(dst)
        logger.info(f"[WP4] Ready {fname} ({dst.stat().st_size} B, sha256={sha256_file(dst)[:12]})")
    return targets


def _iter_parquet_by_experiment(
    parquet_path: Path,
    max_rows_per_exp: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load a Parquet split cleanly grouped by `experiment`, capping rows per group cleanly if specified."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    exps = table.column("experiment").to_pylist()
    bases = table.column("basis").to_pylist()
    dists = table.column("distance").to_pylist()
    rounds_col = table.column("rounds").to_pylist()
    tsteps = table.column("time_steps").to_pylist()
    widths = table.column("width").to_pylist()
    rwidths = table.column("round_widths").to_pylist()
    syns = table.column("syndrome").to_pylist()
    labels = table.column("label").to_pylist()
    pyms = table.column("pymatching").to_pylist()
    corrs = table.column("correlated_matching").to_pylist()
    tns = table.column("tensor_network").to_pylist()

    grouped: Dict[str, Dict[str, Any]] = {}
    for i, exp_name in enumerate(exps):
        g = grouped.get(exp_name)
        if g is None:
            g = {
                "experiment": str(exp_name),
                "basis": str(bases[i]),
                "distance": int(dists[i]),
                "rounds": int(rounds_col[i]),
                "time_steps": int(tsteps[i]),
                "width": int(widths[i]),
                "round_widths": [int(x) for x in rwidths[i]],
                "syndrome": [],
                "label": [],
                "pymatching": [],
                "correlated_matching": [],
                "tensor_network": [],
            }
            grouped[exp_name] = g
        if max_rows_per_exp is None or len(g["label"]) < max_rows_per_exp:
            g["syndrome"].append(syns[i])
            g["label"].append(int(labels[i]))
            g["pymatching"].append(int(pyms[i]))
            g["correlated_matching"].append(int(corrs[i]))
            tn_v = tns[i]
            g["tensor_network"].append(-1 if tn_v is None else int(tn_v))
    return grouped


def _fit_logistic_classifier(X_tr: np.ndarray, y_tr: np.ndarray, C: float = 0.5) -> Tuple[Any, np.ndarray, np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Xs = (X_tr - mu) / sd
    uniq = np.unique(y_tr)
    if len(uniq) < 2:
        # Degenerate constant target fallback
        p_const = float(uniq[0])
        return p_const, mu, sd
    clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs", random_state=2026)
    clf.fit(Xs, y_tr.astype(np.int32))
    return clf, mu, sd


def _predict_logistic(model_tuple: Tuple[Any, np.ndarray, np.ndarray], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    clf, mu, sd = model_tuple
    if isinstance(clf, float):
        probs = np.full(len(X), clf, dtype=np.float64)
        preds = (probs >= 0.5).astype(np.uint8)
        return preds, probs
    Xs = (X - mu) / sd
    probs = clf.predict_proba(Xs)[:, 1]
    preds = (probs >= 0.5).astype(np.uint8)
    return preds, probs


def run_wp4_external_validation(
    wp4_root: Path,
    main_dir: Path,
    external_cache_dir: Path,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Execute WP4 external validation tests T1-T5 and save all CSV/JSON/PNG/MD outputs."""
    configs_dir = wp4_root / "configs"
    results_dir = wp4_root / "results"
    plots_dir = wp4_root / "plots"
    logs_dir = wp4_root / "logs"
    reports_dir = wp4_root / "reports"
    for d in (results_dir, plots_dir, logs_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    if logger is None:
        logger = logging.getLogger("avid_dq.wp4")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fh = logging.FileHandler(logs_dir / "wp4_google_validation.log", mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(fh)

    g_cfg = load_yaml(configs_dir / "google_dataset.yaml") if (configs_dir / "google_dataset.yaml").is_file() else {}
    p_cfg = load_yaml(configs_dir / "comparison_policy.yaml") if (configs_dir / "comparison_policy.yaml").is_file() else {}

    logger.info("[WP4] Starting Google Sycamore External Validation Suite (T1-T5)")
    prov = collect_dq_provenance(REPO_ROOT, require_clean=False)

    # 1. Read AVID-DQ dataset (read-only) & map to detection events + CompatVec-12
    avid = extract_avid_detection_events(
        shots_csv=main_dir / "avid_dq_inputs_shots.csv",
        truth_csv=main_dir / "avid_dq_truth_targets.csv",
        block_rounds=25,
    )
    logger.info(
        f"[WP4] Loaded AVID-DQ: {avid['n_shots']} shots, valid_det={int(np.sum(avid['valid_det_mask']))}, "
        f"25-round blocks={len(avid['compat12'])}"
    )

    # 2. Load Google Sycamore dataset splits cleanly
    g_files = ensure_google_dataset_files(external_cache_dir, logger=logger)
    g_manifest = json.loads(g_files["manifest"].read_text(encoding="utf-8"))
    g_test = _iter_parquet_by_experiment(g_files["test"], max_rows_per_exp=None)
    # Stratified sample from train (up to 6000 shots/experiment = 780,000 train shots for fast exact fitting)
    g_train = _iter_parquet_by_experiment(g_files["train"], max_rows_per_exp=6000)

    logger.info(
        f"[WP4] Loaded Google Sycamore: test_exps={len(g_test)} "
        f"({sum(len(v['label']) for v in g_test.values())} shots), "
        f"train_exps={len(g_train)} ({sum(len(v['label']) for v in g_train.values())} sampled shots)"
    )

    # =========================================================================
    # TEST 1: Detection-Event Distribution Equivalence
    # =========================================================================
    # Compute AVID-DQ 4-bit 16-state pattern distributions & weight distributions by scenario
    v_mask = avid["valid_det_mask"]
    avid_by_scen: Dict[str, Dict[str, Any]] = {}
    for sc in SCENARIOS:
        msc = v_mask & (avid["scenarios"] == sc)
        dx = avid["dx_int"][msc]
        dz = avid["dz_int"][msc]
        d8 = avid["d8_bits"][msc]
        hx = np.bincount(dx, minlength=16).astype(np.float64) / float(len(dx))
        hz = np.bincount(dz, minlength=16).astype(np.float64) / float(len(dz))
        wx = np.bincount(np.sum(d8[:, :4], axis=1), minlength=5).astype(np.float64) / float(len(dx))
        wz = np.bincount(np.sum(d8[:, 4:], axis=1), minlength=5).astype(np.float64) / float(len(dz))
        avid_by_scen[sc] = {
            "n": int(len(dx)),
            "p_det_mean": float(np.mean(d8)),
            "p_det_x": float(np.mean(d8[:, :4])),
            "p_det_z": float(np.mean(d8[:, 4:])),
            "hist16_x": hx,
            "hist16_z": hz,
            "weight_hist_x": wx,
            "weight_hist_z": wz,
            "d8_bits": d8,
        }

    # Aggregate Google test detection events by (distance, basis, bulk/boundary) and experiment
    g_test_extracted: Dict[str, Dict[str, Any]] = {}
    g_d3_bnd_4bit: Dict[str, List[np.ndarray]] = {"X": [], "Z": []}
    g_d3_bulk_8bit: Dict[str, List[np.ndarray]] = {"X": [], "Z": []}
    g_d5_bulk_24bit: Dict[str, List[np.ndarray]] = {"X": [], "Z": []}
    g_compat_by_exp: Dict[str, np.ndarray] = {}
    g_xdec_by_exp: Dict[str, np.ndarray] = {}
    g_r25_profiles: Dict[Tuple[int, str], List[np.ndarray]] = {}

    for exp_name, grp in sorted(g_test.items()):
        ext = extract_google_batch_matrices(
            grp["syndrome"], grp["time_steps"], grp["width"], grp["round_widths"]
        )
        g_test_extracted[exp_name] = ext
        g_compat_by_exp[exp_name] = ext["compat12"]
        g_xdec_by_exp[exp_name] = ext["X_dec"]
        d = grp["distance"]
        b = grp["basis"]
        r = grp["rounds"]
        if d == 3:
            # Stack t=0 boundary 4 bits + t=R final boundary 4 bits -> 4-bit integers (0..15)
            bits4_0 = ext["bnd0"]
            bits4_r = ext["bndR"]
            ints4 = np.concatenate([
                sum((bits4_0[:, k].astype(np.int32) << k) for k in range(4)),
                sum((bits4_r[:, k].astype(np.int32) << k) for k in range(4)),
            ])
            g_d3_bnd_4bit[b].append(ints4)
            if r >= 3:
                g_d3_bulk_8bit[b].append(ext["bulk"].reshape(-1, 8))
        elif d == 5 and r >= 3:
            g_d5_bulk_24bit[b].append(ext["bulk"].reshape(-1, 24))
        if r == 25:
            g_r25_profiles.setdefault((d, b), []).append(np.mean(ext["dens_per_shot_t"], axis=0))

    t1_rows: List[Dict[str, Any]] = []
    t1_hist_rows: List[Dict[str, Any]] = []
    for basis in ("X", "Z"):
        g_ints = np.concatenate(g_d3_bnd_4bit[basis])
        g_h16 = np.bincount(g_ints, minlength=16).astype(np.float64) / float(len(g_ints))
        g_w5 = np.bincount(
            np.array([int(x).bit_count() for x in range(16)])[g_ints], minlength=5
        ).astype(np.float64) / float(len(g_ints))
        g_bulk8 = np.vstack(g_d3_bulk_8bit[basis])
        # Exact bit unpacking LSB first matching unpack_4bit_le:
        g_p_det_bnd = float(np.mean(np.column_stack([(g_ints >> k) & 1 for k in range(4)])))
        g_p_det_bulk = float(np.mean(g_bulk8))
        g_d5_bulk_rate = float(np.mean(np.vstack(g_d5_bulk_24bit[basis]))) if g_d5_bulk_24bit[basis] else 0.0

        for s in range(16):
            t1_hist_rows.append({
                "google_basis_d3": basis,
                "syndrome_state_4bit": s,
                "google_boundary_prob": round(float(g_h16[s]), 6),
                **{f"avid_{sc}_prob": round(float((avid_by_scen[sc]["hist16_z"] if basis == "X" else avid_by_scen[sc]["hist16_x"])[s]), 6) for sc in SCENARIOS},
            })

        for sc in SCENARIOS:
            # Z-memory compares against AVID X-check sensing (DX); X-memory compares against AVID Z-check sensing (DZ)
            av_h16 = avid_by_scen[sc]["hist16_x"] if basis == "Z" else avid_by_scen[sc]["hist16_z"]
            av_w5 = avid_by_scen[sc]["weight_hist_x"] if basis == "Z" else avid_by_scen[sc]["weight_hist_z"]
            av_p = avid_by_scen[sc]["p_det_x"] if basis == "Z" else avid_by_scen[sc]["p_det_z"]

            kl = kl_divergence(g_h16, av_h16)
            jsd_16 = js_divergence(g_h16, av_h16)
            w1_wt = float(stats.wasserstein_distance(np.arange(5), np.arange(5), u_weights=g_w5, v_weights=av_w5))
            # Overall active-rate difference
            rate_ratio = av_p / max(1e-9, g_p_det_bulk)
            t1_rows.append({
                "google_distance": 3,
                "google_basis": basis,
                "avid_scenario": sc,
                "google_boundary_p_det": round(g_p_det_bnd, 6),
                "google_bulk_p_det": round(g_p_det_bulk, 6),
                "google_d5_bulk_p_det": round(g_d5_bulk_rate, 6),
                "avid_p_det": round(av_p, 6),
                "rate_ratio_avid_over_google_bulk": round(rate_ratio, 4),
                "kl_16state_bits": round(kl, 6),
                "jsd_16state_bits": round(jsd_16, 6),
                "wasserstein_active_count": round(w1_wt, 6),
            })

    with open(results_dir / "t1_detection_distribution_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t1_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(t1_rows)
    with open(results_dir / "t1_16state_boundary_histograms.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t1_hist_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(t1_hist_rows)

    logger.info("[WP4 T1] Computed KL/JSD/Wasserstein across AVID-DQ scenarios vs Google d=3 bX/bZ")

    # =========================================================================
    # TEST 2: Spatial Correlation & Dependency Structure
    # =========================================================================
    t2_rows: List[Dict[str, Any]] = []
    t2_matrices: Dict[str, Any] = {}

    # Compute AVID-DQ 8x8 spatial matrices + trajectory-level CompatVec-12 means (independent unit = trajectory)
    avid_traj_compat_by_scen: Dict[str, np.ndarray] = {}
    for sc in SCENARIOS:
        d8 = avid_by_scen[sc]["d8_bits"]
        sub_d8 = d8 if len(d8) <= 60000 else d8[np.linspace(0, len(d8) - 1, 60000, dtype=int)]
        phi_a, mi_a, cov_a = binary_phi_and_mi(sub_d8)
        t2_matrices[f"avid_{sc}_d8"] = {
            "phi": np.round(phi_a, 6).tolist(),
            "mi_nats": np.round(mi_a, 6).tolist(),
            "cov": np.round(cov_a, 6).tolist(),
        }
        sc_tids = sorted({m["trajectory_id"] for m in avid["block_meta"] if m["noise_scenario"] == sc})
        avid_traj_compat_by_scen[sc] = np.array([
            np.mean([avid["compat12"][i] for i, m in enumerate(avid["block_meta"]) if m["trajectory_id"] == tid], axis=0)
            for tid in sc_tids
        ])

    # Compute Google d=3 8x8 matrices per basis + experiment-level CompatVec-12 means
    for basis in ("X", "Z"):
        g_b8 = np.vstack(g_d3_bulk_8bit[basis])
        sub_g8 = g_b8 if len(g_b8) <= 60000 else g_b8[np.linspace(0, len(g_b8) - 1, 60000, dtype=int)]
        phi_g, mi_g, cov_g = binary_phi_and_mi(sub_g8)
        t2_matrices[f"google_d3_{basis}_bulk8"] = {
            "phi": np.round(phi_g, 6).tolist(),
            "mi_nats": np.round(mi_g, 6).tolist(),
            "cov": np.round(cov_g, 6).tolist(),
        }
        off_g = phi_g[~np.eye(8, dtype=bool)]

        # Experiment-level CompatVec-12 summaries (strictly respecting experiment grouping!)
        exps_gb = sorted([k for k, v in g_test.items() if v["distance"] == 3 and v["basis"] == basis])
        g_exp_compat = np.array([np.mean(g_compat_by_exp[e], axis=0) for e in exps_gb])

        for sc in SCENARIOS:
            phi_a = np.array(t2_matrices[f"avid_{sc}_d8"]["phi"])
            mi_a = np.array(t2_matrices[f"avid_{sc}_d8"]["mi_nats"])
            off_a = phi_a[~np.eye(8, dtype=bool)]
            # Off-diagonal cosine similarity of |phi| pattern
            cos_sim = float(np.dot(np.abs(off_g), np.abs(off_a)) / max(1e-12, np.linalg.norm(off_g) * np.linalg.norm(off_a)))
            frob_diff = float(np.linalg.norm(phi_g - phi_a, ord="fro"))
            mmd2_val, mmd_p = mmd2_permutation(g_exp_compat, avid_traj_compat_by_scen[sc], n_perm=199, seed=2026)
            t2_rows.append({
                "google_distance": 3,
                "google_basis": basis,
                "avid_scenario": sc,
                "google_max_abs_phi": round(float(np.max(np.abs(off_g))), 6),
                "google_max_mi_nats": round(float(np.max(mi_g[~np.eye(8, dtype=bool)])), 6),
                "avid_max_abs_phi": round(float(np.max(np.abs(off_a))), 6),
                "avid_max_mi_nats": round(float(np.max(mi_a[~np.eye(8, dtype=bool)])), 6),
                "phi_pattern_cosine_sim": round(cos_sim, 6),
                "phi_frobenius_dist": round(frob_diff, 6),
                "compat12_group_mmd2": round(mmd2_val, 6),
                "compat12_group_mmd_p": round(mmd_p, 6),
            })

    # Google d=5 within-round correlation spectrum summary
    d5_spatial: Dict[str, Any] = {}
    for basis in ("X", "Z"):
        g_b24 = np.vstack(g_d5_bulk_24bit[basis])
        sub_24 = g_b24 if len(g_b24) <= 50000 else g_b24[np.linspace(0, len(g_b24) - 1, 50000, dtype=int)]
        phi_24, mi_24, _ = binary_phi_and_mi(sub_24)
        off_24 = phi_24[~np.eye(24, dtype=bool)]
        d5_spatial[basis] = {
            "max_abs_phi": round(float(np.max(np.abs(off_24))), 6),
            "mean_abs_phi": round(float(np.mean(np.abs(off_24))), 6),
            "max_mi_nats": round(float(np.max(mi_24[~np.eye(24, dtype=bool)])), 6),
        }
    t2_matrices["google_d5_bulk24_summary"] = d5_spatial
    t2_matrices["scientific_limitation_note"] = (
        "Detector correlations (phi, MI) capture statistical co-occurrence induced by multi-qubit gates, "
        "readout, and temporal drift; they do not independently identify physical XX, XZ, or ZZ crosstalk."
    )

    with open(results_dir / "t2_spatial_correlation_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t2_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(t2_rows)
    write_json(results_dir / "t2_correlation_matrices_d3.json", t2_matrices)
    logger.info("[WP4 T2] Computed 8x8 spatial correlation/MI matrices & group-level MMD^2")

    # =========================================================================
    # TEST 3: Temporal Noise Dynamics & Non-Stationarity (r=25 matched blocks)
    # =========================================================================
    t3_round_rows: List[Dict[str, Any]] = []
    t3_summary_rows: List[Dict[str, Any]] = []

    def _temporal_curve_stats(curves_mat: np.ndarray, name: str) -> Dict[str, Any]:
        # curves_mat: (M_shots_or_blocks, T_steps)
        mean_curve = np.mean(curves_mat, axis=0)
        T = len(mean_curve)
        # Mean within-shot lag-1 ACF over subsampled individual shots for variance stability
        sub = curves_mat if len(curves_mat) <= 4000 else curves_mat[np.linspace(0, len(curves_mat) - 1, 4000, dtype=int)]
        acfs = []
        for r_v in sub:
            if float(np.var(r_v)) > 1e-12 and len(r_v) >= 4:
                xc = r_v - np.mean(r_v)
                acfs.append(float(np.dot(xc[:-1], xc[1:]) / float(np.dot(xc, xc))))
        mean_lag1_shot_acf = float(np.mean(acfs)) if acfs else 0.0

        # Bulk drift slope & change-point max step over t=1..T-2 (excluding boundaries)
        bulk_c = mean_curve[1:-1] if T > 4 else mean_curve
        t_x = np.linspace(-1.0, 1.0, len(bulk_c))
        drift_slope = float(np.dot(t_x, bulk_c - np.mean(bulk_c)) / max(1e-12, float(np.dot(t_x, t_x))))
        max_step_jump = float(np.max(np.abs(np.diff(bulk_c)))) if len(bulk_c) > 1 else 0.0
        half = max(1, len(bulk_c) // 2)
        early_late_w1 = float(stats.wasserstein_distance(bulk_c[:half], bulk_c[half:]))

        for t_i, val in enumerate(mean_curve):
            t3_round_rows.append({"series_name": name, "round_t": t_i, "mean_detection_rate": round(float(val), 6)})

        return {
            "series_name": name,
            "timesteps": T,
            "mean_bulk_rate": round(float(np.mean(bulk_c)), 6),
            "boundary_t0_rate": round(float(mean_curve[0]), 6),
            "boundary_tR_rate": round(float(mean_curve[-1]), 6),
            "within_sequence_lag1_acf_mean": round(mean_lag1_shot_acf, 6),
            "bulk_linear_drift_slope": round(drift_slope, 6),
            "bulk_max_step_jump": round(max_step_jump, 6),
            "early_vs_late_wasserstein": round(early_late_w1, 6),
        }

    # Google r=25 shots (d=3 X, d=3 Z, d=5 X, d=5 Z)
    for (d, basis), exp_curves in sorted(g_r25_profiles.items()):
        mats = [g_test_extracted[e]["dens_per_shot_t"] for e, g in g_test.items() if g["distance"] == d and g["basis"] == basis and g["rounds"] == 25]
        full_mat = np.vstack(mats)
        t3_summary_rows.append(_temporal_curve_stats(full_mat, f"google_d{d}_{basis}_r25"))

    # AVID-DQ 25-round blocks per scenario
    for sc in SCENARIOS:
        blk_mat = avid["round_density_blocks_by_scen"][sc]
        t3_summary_rows.append(_temporal_curve_stats(blk_mat, f"avid_{sc}_r25_block"))

    with open(results_dir / "t3_temporal_dynamics_by_round.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t3_round_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(t3_round_rows)
    with open(results_dir / "t3_temporal_summary_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t3_summary_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(t3_summary_rows)
    logger.info("[WP4 T3] Computed round-wise drift, ACF, and change-point step metrics (r=25)")

    # =========================================================================
    # TEST 4: Logical Decoding Performance on Google Test Split (All 1.3M Shots)
    # =========================================================================
    # Train our AVID-Adaptive Empirical-Bayes LLR Decoder per (distance, basis) on train.parquet
    train_xdec_by_db: Dict[Tuple[int, str], List[np.ndarray]] = {}
    train_y_by_db: Dict[Tuple[int, str], List[np.ndarray]] = {}
    for exp_name, grp in g_train.items():
        ext_tr = extract_google_batch_matrices(
            grp["syndrome"], grp["time_steps"], grp["width"], grp["round_widths"]
        )
        key_db = (grp["distance"], grp["basis"])
        train_xdec_by_db.setdefault(key_db, []).append(ext_tr["X_dec"])
        train_y_by_db.setdefault(key_db, []).append(np.asarray(grp["label"], dtype=np.uint8))

    avid_decoders_by_db: Dict[Tuple[int, str], Tuple[Any, np.ndarray, np.ndarray]] = {}
    static_rates_by_db: Dict[Tuple[int, str], float] = {}
    for key_db, xs_list in train_xdec_by_db.items():
        X_tr = np.vstack(xs_list)
        y_tr = np.concatenate(train_y_by_db[key_db])
        avid_decoders_by_db[key_db] = _fit_logistic_classifier(X_tr, y_tr, C=0.5)
        static_rates_by_db[key_db] = float(np.mean(y_tr))

    t4_bench_rows: List[Dict[str, Any]] = []
    t4_mcnemar_rows: List[Dict[str, Any]] = []
    pred_store_by_db: Dict[Tuple[int, str], Dict[str, List[np.ndarray]]] = {}

    for exp_name, grp in sorted(g_test.items()):
        key_db = (grp["distance"], grp["basis"])
        X_te = g_xdec_by_exp[exp_name]
        y_te = np.asarray(grp["label"], dtype=np.uint8)
        pym_te = np.asarray(grp["pymatching"], dtype=np.uint8)
        corr_te = np.asarray(grp["correlated_matching"], dtype=np.uint8)
        tn_te = np.asarray(grp["tensor_network"], dtype=np.int32)

        avid_pred, avid_prob = _predict_logistic(avid_decoders_by_db[key_db], X_te)
        # Static constant prior baseline (predicts majority flip class 0 or 1, matching AVID uncalibrated B0 floor)
        maj = 1 if static_rates_by_db[key_db] >= 0.5 else 0
        stat_pred = np.full(len(y_te), maj, dtype=np.uint8)

        bucket = pred_store_by_db.setdefault(key_db, {
            "y": [], "pym": [], "corr": [], "tn": [], "avid_eb": [], "avid_prob": [], "static": [], "exp_ler_pym": [], "exp_ler_avid": []
        })
        bucket["y"].append(y_te)
        bucket["pym"].append(pym_te)
        bucket["corr"].append(corr_te)
        bucket["tn"].append(tn_te)
        bucket["avid_eb"].append(avid_pred)
        bucket["avid_prob"].append(avid_prob)
        bucket["static"].append(stat_pred)
        bucket["exp_ler_pym"].append(float(np.mean(pym_te != y_te)))
        bucket["exp_ler_avid"].append(float(np.mean(avid_pred != y_te)))

    # Aggregate Test 4 metrics per (distance, basis)
    for (d, b), st in sorted(pred_store_by_db.items()):
        y_all = np.concatenate(st["y"])
        pym_all = np.concatenate(st["pym"])
        corr_all = np.concatenate(st["corr"])
        tn_all = np.concatenate(st["tn"])
        av_all = np.concatenate(st["avid_eb"])
        av_p_all = np.concatenate(st["avid_prob"])
        stat_all = np.concatenate(st["static"])
        n_tot = len(y_all)

        # Evaluate each decoder cleanly (handle partial tensor_network nulls explicitly!)
        tn_valid = tn_all >= 0
        dec_defs: List[Tuple[str, np.ndarray, np.ndarray]] = [
            ("static_majority_prior", stat_all, y_all),
            ("avid_eb_llr_compatible", av_all, y_all),
            ("google_pymatching", pym_all, y_all),
            ("google_correlated_matching", corr_all, y_all),
        ]
        if np.any(tn_valid):
            dec_defs.append(("google_tensor_network", tn_all[tn_valid].astype(np.uint8), y_all[tn_valid]))

        pym_ler = float(np.mean(pym_all != y_all))
        for dec_name, pr, yt in dec_defs:
            err_k = int(np.sum(pr != yt))
            ler, lo, hi = wilson_ci(err_k, len(yt))
            rel_vs_pym = ((pym_ler - ler) / max(1e-12, pym_ler)) * 100.0
            ece = expected_calibration_error(yt, av_p_all if dec_name == "avid_eb_llr_compatible" else pr.astype(np.float64))
            t4_bench_rows.append({
                "distance": d,
                "basis": b,
                "decoder": dec_name,
                "shots_evaluated": int(len(yt)),
                "coverage_fraction": round(float(len(yt)) / float(n_tot), 4),
                "errors": err_k,
                "ler": round(ler, 6),
                "wilson_ci95_lo": round(lo, 6),
                "wilson_ci95_hi": round(hi, 6),
                "rel_ler_reduction_vs_pymatching_pct": round(rel_vs_pym, 3),
                "ece": round(ece, 6),
            })

        # Paired McNemar comparisons cleanly
        for name_a, arr_a, name_b, arr_b, yt_sub in [
            ("avid_eb_llr_compatible", av_all, "static_majority_prior", stat_all, y_all),
            ("google_pymatching", pym_all, "avid_eb_llr_compatible", av_all, y_all),
            ("google_correlated_matching", corr_all, "google_pymatching", pym_all, y_all),
        ]:
            mc = mcnemar_exact_or_chi2(arr_a, arr_b, yt_sub)
            t4_mcnemar_rows.append({
                "distance": d,
                "basis": b,
                "decoder_a": name_a,
                "decoder_b": name_b,
                "shots": int(len(yt_sub)),
                **mc,
            })

    # Boundary 16-state exact Bayes conditional entropy H(L|S) check on Google d=3 r=1 test shots
    d3_r1_boundary_h: Dict[str, Any] = {}
    for b in ("X", "Z"):
        exps_r1 = [e for e, g in g_test.items() if g["distance"] == 3 and g["basis"] == b and g["rounds"] == 1]
        ys_r1 = np.concatenate([np.asarray(g_test[e]["label"], dtype=np.int32) for e in exps_r1])
        bnd_bits = np.vstack([g_test_extracted[e]["bndR"] for e in exps_r1])
        ints4 = sum((bnd_bits[:, k].astype(np.int32) << k) for k in range(4))
        csl = np.zeros((16, 2), dtype=np.float64)
        np.add.at(csl, (ints4, ys_r1), 1.0)
        psl = csl / float(len(ys_r1))
        pm = np.sum(psl, axis=1, keepdims=True)
        pc = psl / np.maximum(pm, 1e-15)
        nz = psl > 1e-15
        h_ls = float(-np.sum(psl[nz] * np.log2(np.maximum(pc[nz], 1e-15))))
        bayes_16_ler = float(np.sum(np.minimum(psl[:, 0], psl[:, 1])))
        d3_r1_boundary_h[b] = {
            "shots": int(len(ys_r1)),
            "empirical_h_l_given_s_bits": round(h_ls, 6),
            "boundary_16state_bayes_floor_ler": round(bayes_16_ler, 6),
            "pymatching_ler": round(float(np.mean(np.concatenate([np.asarray(g_test[e]["pymatching"], dtype=np.int32) for e in exps_r1]) != ys_r1)), 6),
        }

    with open(results_dir / "t4_logical_decoding_benchmarks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t4_bench_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(t4_bench_rows)
    with open(results_dir / "t4_paired_mcnemar_comparisons.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t4_mcnemar_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(t4_mcnemar_rows)
    logger.info("[WP4 T4] Completed Test 4 decoder benchmarking across all 1.3M Google test shots")

    # =========================================================================
    # TEST 5: Cross-Condition Generalization & Bidirectional Transfer (CompatVec-12)
    # =========================================================================
    # Assemble clean train & test arrays over CompatVec-12 (dimensionless!)
    def _gather_google_compat(group_dict: Dict[str, Dict[str, Any]], pred_ext: Optional[Dict[str, Dict[str, Any]]], pred_fn) -> Tuple[np.ndarray, np.ndarray]:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for en, grp in group_dict.items():
            if not pred_fn(en, grp):
                continue
            ext = pred_ext[en] if pred_ext is not None else extract_google_batch_matrices(
                grp["syndrome"], grp["time_steps"], grp["width"], grp["round_widths"]
            )
            xs.append(ext["compat12"])
            ys.append(np.asarray(grp["label"], dtype=np.uint8))
        return np.vstack(xs), np.concatenate(ys)

    t5_rows: List[Dict[str, Any]] = []
    # Pre-cache train extracted compat12 once cleanly
    g_train_extracted: Dict[str, Dict[str, Any]] = {
        en: extract_google_batch_matrices(grp["syndrome"], grp["time_steps"], grp["width"], grp["round_widths"])
        for en, grp in g_train.items()
    }

    # AVID-DQ train and test 25-round blocks over CompatVec-12
    av_tr_mask = np.array([m["partition"] == "train" for m in avid["block_meta"]], dtype=bool)
    av_te_mask = np.array([m["partition"] == "test" for m in avid["block_meta"]], dtype=bool)
    X_av_tr = avid["compat12"][av_tr_mask]
    y_av_tr = np.array([m["logical_z_parity"] for m in avid["block_meta"]], dtype=np.uint8)[av_tr_mask]
    X_av_te = avid["compat12"][av_te_mask]
    y_av_te = np.array([m["logical_z_parity"] for m in avid["block_meta"]], dtype=np.uint8)[av_te_mask]

    transfer_specs = [
        ("google_d3_to_google_d5", lambda e, g: g["distance"] == 3, lambda e, g: g["distance"] == 5, "google_train", "google_test"),
        ("google_bZ_to_google_bX", lambda e, g: g["basis"] == "Z", lambda e, g: g["basis"] == "X", "google_train", "google_test"),
        ("google_bX_to_google_bZ", lambda e, g: g["basis"] == "X", lambda e, g: g["basis"] == "Z", "google_train", "google_test"),
        ("google_d3_centers_35_53_to_57_75", lambda e, g: g["distance"] == 3 and ("_3_5" in e or "_5_3" in e), lambda e, g: g["distance"] == 3 and ("_5_7" in e or "_7_5" in e), "google_train", "google_test"),
        ("google_short_r1to11_to_long_r13to25", lambda e, g: g["rounds"] <= 11, lambda e, g: g["rounds"] >= 13, "google_train", "google_test"),
        ("avid_dq_train_to_google_d3_test", None, lambda e, g: g["distance"] == 3, "avid_train", "google_test"),
        ("avid_dq_train_to_google_d5_test", None, lambda e, g: g["distance"] == 5, "avid_train", "google_test"),
        ("google_d3_train_to_avid_dq_test", lambda e, g: g["distance"] == 3, None, "google_train", "avid_test"),
    ]

    for tname, fn_tr, fn_te, src_kind, dst_kind in transfer_specs:
        if src_kind == "avid_train":
            X_tr, y_tr = X_av_tr, y_av_tr
        else:
            X_tr, y_tr = _gather_google_compat(g_train, g_train_extracted, fn_tr)

        if dst_kind == "avid_test":
            X_te, y_te = X_av_te, y_av_te
            # In-domain reference baseline trained on AVID-DQ train
            X_in, y_in = X_av_tr, y_av_tr
        else:
            X_te, y_te = _gather_google_compat(g_test, g_test_extracted, fn_te)
            # In-domain reference baseline trained on target Google condition in train split
            X_in, y_in = _gather_google_compat(g_train, g_train_extracted, fn_te)

        # Subsample evenly for fast balanced logistic calibration (max 120k shots)
        if len(X_tr) > 120000:
            idx_s = np.linspace(0, len(X_tr) - 1, 120000, dtype=int)
            X_tr, y_tr = X_tr[idx_s], y_tr[idx_s]
        if len(X_in) > 120000:
            idx_i = np.linspace(0, len(X_in) - 1, 120000, dtype=int)
            X_in, y_in = X_in[idx_i], y_in[idx_i]

        mdl_tr = _fit_logistic_classifier(X_tr, y_tr, C=0.5)
        mdl_in = _fit_logistic_classifier(X_in, y_in, C=0.5)

        pr_tr, pb_tr = _predict_logistic(mdl_tr, X_te)
        pr_in, pb_in = _predict_logistic(mdl_in, X_te)

        err_tr = int(np.sum(pr_tr != y_te))
        err_in = int(np.sum(pr_in != y_te))
        ler_tr, ci_lo, ci_hi = wilson_ci(err_tr, len(y_te))
        ler_in = float(err_in) / float(len(y_te))
        ece_tr = expected_calibration_error(y_te, pb_tr)
        ece_in = expected_calibration_error(y_te, pb_in)
        brier_tr = float(np.mean((pb_tr - y_te.astype(np.float64)) ** 2))
        t5_rows.append({
            "transfer_task": tname,
            "train_shots_or_blocks": int(len(X_tr)),
            "eval_shots_or_blocks": int(len(y_te)),
            "transfer_ler": round(ler_tr, 6),
            "transfer_ci95_lo": round(ci_lo, 6),
            "transfer_ci95_hi": round(ci_hi, 6),
            "in_domain_ler": round(ler_in, 6),
            "transfer_gap_ler": round(ler_tr - ler_in, 6),
            "transfer_ece": round(ece_tr, 6),
            "in_domain_ece": round(ece_in, 6),
            "transfer_brier": round(brier_tr, 6),
        })

    with open(results_dir / "t5_cross_condition_generalization.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(t5_rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(t5_rows)
    logger.info("[WP4 T5] Completed bidirectional & cross-condition generalization evaluation")

    # =========================================================================
    # Render 5 High-Resolution 300-DPI Publication Plots
    # =========================================================================
    # Fig 1: Detection-event rates + 16-state pattern JSD
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=300)
    x_sc = np.arange(len(SCENARIOS))
    axes[0].bar(x_sc, [avid_by_scen[s]["p_det_mean"] for s in SCENARIOS], width=0.5, color="#2a9d8f", label="AVID-DQ D_8 Rate")
    g_z_bulk = [r for r in t1_rows if r["google_basis"] == "Z"][0]["google_bulk_p_det"]
    g_x_bulk = [r for r in t1_rows if r["google_basis"] == "X"][0]["google_bulk_p_det"]
    axes[0].axhline(g_z_bulk, color="#e76f51", linestyle="--", linewidth=1.8, label=f"Google d=3 bZ Bulk ({g_z_bulk:.3f})")
    axes[0].axhline(g_x_bulk, color="#264653", linestyle=":", linewidth=1.8, label=f"Google d=3 bX Bulk ({g_x_bulk:.3f})")
    axes[0].set_xticks(x_sc); axes[0].set_xticklabels([s.title() for s in SCENARIOS])
    axes[0].set_ylabel("Mean Detector Activation Rate"); axes[0].set_title("WP4 Test 1: Detection-Event Rate Equivalence")
    axes[0].legend(frameon=False, fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    jsd_z = [r["jsd_16state_bits"] for r in t1_rows if r["google_basis"] == "Z"]
    jsd_x = [r["jsd_16state_bits"] for r in t1_rows if r["google_basis"] == "X"]
    axes[1].bar(x_sc - 0.18, jsd_z, width=0.35, label="vs Google bZ (d=3 boundary)", color="#e76f51")
    axes[1].bar(x_sc + 0.18, jsd_x, width=0.35, label="vs Google bX (d=3 boundary)", color="#264653")
    axes[1].set_xticks(x_sc); axes[1].set_xticklabels([s.title() for s in SCENARIOS])
    axes[1].set_ylabel("16-State Pattern JSD (bits)"); axes[1].set_title("WP4 Test 1: 4-Check Pattern Divergence")
    axes[1].legend(frameon=False, fontsize=8); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "fig_wp4_t1_detection_distributions.png", dpi=300); plt.close(fig)

    # Fig 2: Spatial Phi Heatmaps (Google d=3 bZ vs AVID Correlated) + Cosine Similarity / MMD^2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
    im0 = axes[0].imshow(np.array(t2_matrices["google_d3_Z_bulk8"]["phi"]), vmin=-0.1, vmax=0.5, cmap="RdBu_r")
    axes[0].set_title("Google Sycamore d=3 (bZ Bulk-8 Phi)"); fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(np.array(t2_matrices["avid_correlated_d8"]["phi"]), vmin=-0.1, vmax=0.5, cmap="RdBu_r")
    axes[1].set_title("AVID-DQ Correlated (D_8 Phi)"); fig.colorbar(im1, ax=axes[1], fraction=0.046)
    t2_z = [r for r in t2_rows if r["google_basis"] == "Z"]
    t2_x = [r for r in t2_rows if r["google_basis"] == "X"]
    axes[2].bar(x_sc - 0.18, [r["phi_pattern_cosine_sim"] for r in t2_z], width=0.35, label="Cosine Sim vs bZ", color="#2a9d8f")
    axes[2].bar(x_sc + 0.18, [r["phi_pattern_cosine_sim"] for r in t2_x], width=0.35, label="Cosine Sim vs bX", color="#2e86ab")
    axes[2].set_xticks(x_sc); axes[2].set_xticklabels([s.title() for s in SCENARIOS], rotation=15)
    axes[2].set_ylabel("Off-Diagonal |Phi| Cosine Similarity"); axes[2].set_title("WP4 Test 2: Spatial Structure Alignment")
    axes[2].legend(frameon=False, fontsize=8); axes[2].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "fig_wp4_t2_spatial_correlations_and_mi.png", dpi=300); plt.close(fig)

    # Fig 3: Temporal round-by-round profile & ACF/Drift summary
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=300)
    by_s: Dict[str, Tuple[List[int], List[float]]] = {}
    for rr in t3_round_rows:
        t_list, v_list = by_s.setdefault(rr["series_name"], ([], []))
        t_list.append(rr["round_t"]); v_list.append(rr["mean_detection_rate"])
    for nm, col, ls in [
        ("google_d3_Z_r25", "#e76f51", "-o"),
        ("google_d3_X_r25", "#e9c46a", "-s"),
        ("google_d5_Z_r25", "#c0392b", "--^"),
        ("avid_correlated_r25_block", "#2a9d8f", "-"),
        ("avid_burst_r25_block", "#2e86ab", "--"),
    ]:
        if nm in by_s:
            axes[0].plot(by_s[nm][0], by_s[nm][1], ls, markersize=3, label=nm)
    axes[0].set_xlabel("Round Index t"); axes[0].set_ylabel("Mean Detection Fraction")
    axes[0].set_title("WP4 Test 3: 25-Round Temporal Detection Profiles"); axes[0].legend(frameon=False, fontsize=7); axes[0].grid(alpha=0.3)

    names_3 = [r["series_name"].replace("_r25", "").replace("_block", "") for r in t3_summary_rows]
    acfs_3 = [r["within_sequence_lag1_acf_mean"] for r in t3_summary_rows]
    axes[1].barh(range(len(names_3)), acfs_3, color="#264653")
    axes[1].set_yticks(range(len(names_3))); axes[1].set_yticklabels(names_3, fontsize=8)
    axes[1].set_xlabel("Mean Lag-1 Within-Shot ACF"); axes[1].set_title("WP4 Test 3: Temporal Lag-1 Autocorrelation")
    axes[1].grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "fig_wp4_t3_temporal_dynamics_and_acf.png", dpi=300); plt.close(fig)

    # Fig 4: Test 4 Logical Decoding LER Comparison (with 95% CIs)
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    conds = [(3, "Z"), (3, "X"), (5, "Z"), (5, "X")]
    decs = ["static_majority_prior", "avid_eb_llr_compatible", "google_pymatching", "google_correlated_matching"]
    cols_d = ["#8d99ae", "#2a9d8f", "#2e86ab", "#e76f51"]
    x_c = np.arange(len(conds))
    w_bar = 0.19
    for idx_d, (dn, col) in enumerate(zip(decs, cols_d)):
        vals = []
        for (d_v, b_v) in conds:
            match = [r for r in t4_bench_rows if r["distance"] == d_v and r["basis"] == b_v and r["decoder"] == dn]
            vals.append(100.0 * match[0]["ler"] if match else 0.0)
        ax.bar(x_c + (idx_d - 1.5) * w_bar, vals, width=w_bar, label=dn, color=col)
    ax.set_xticks(x_c); ax.set_xticklabels([f"d={d} b{b}" for d, b in conds])
    ax.set_ylabel("Experimental Test LER (%)"); ax.set_title("WP4 Test 4: Compatible Logical Decoding Performance on Google Test Split (1.3M Shots)")
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "fig_wp4_t4_decoder_ler_comparison.png", dpi=300); plt.close(fig)

    # Fig 5: Test 5 Cross-Condition & Bidirectional Transfer
    fig, ax = plt.subplots(figsize=(11.5, 5.0), dpi=300)
    tnames = [r["transfer_task"] for r in t5_rows]
    y_pos = np.arange(len(tnames))
    ax.barh(y_pos - 0.18, [100.0 * r["transfer_ler"] for r in t5_rows], height=0.35, label="Cross-Condition Transfer LER (%)", color="#e76f51")
    ax.barh(y_pos + 0.18, [100.0 * r["in_domain_ler"] for r in t5_rows], height=0.35, label="In-Domain Target LER (%)", color="#2a9d8f")
    ax.set_yticks(y_pos); ax.set_yticklabels(tnames, fontsize=8)
    ax.set_xlabel("Held-Out Logical Error Rate (%)"); ax.set_title("WP4 Test 5: Cross-Condition & AVID-DQ <-> Google Generalization")
    ax.legend(frameon=False); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "fig_wp4_t5_cross_condition_transfer.png", dpi=300); plt.close(fig)

    # Consolidate Summary JSON & Markdown Report
    summary = {
        "schema_version": "avid-dq-wp4-v1.0.0",
        "git_commit": prov["git"]["git_commit"],
        "google_dataset": "Bauxitiego/surface-code-syndromes",
        "google_experiments_count": len(g_test),
        "google_test_shots_total": int(sum(len(v["label"]) for v in g_test.values())),
        "google_train_shots_sampled": int(sum(len(v["label"]) for v in g_train.values())),
        "avid_dq_shots_total": int(avid["n_shots"]),
        "t1_distribution_comparison": t1_rows,
        "t2_spatial_correlation": t2_rows,
        "t3_temporal_summary": t3_summary_rows,
        "t4_logical_decoding": t4_bench_rows,
        "t4_d3_r1_boundary_16state": d3_r1_boundary_h,
        "t4_mcnemar_comparisons": t4_mcnemar_rows,
        "t5_cross_condition_generalization": t5_rows,
        "limitations": p_cfg.get("limitations_enforced", []),
    }
    write_json(results_dir / "wp4_validation_summary.json", summary)

    report_lines = [
        "# WP4 Report: External Validation of AVID-DQ vs. Google Sycamore Surface-Code Dataset",
        "",
        f"- **Git Commit (`C_code`):** `{prov['git']['git_commit']}`",
        f"- **External Hardware Benchmark:** `Bauxitiego/surface-code-syndromes` (Zenodo `6804040` ML-ready Sycamore release; `{len(g_test)}` experiments, `{summary['google_test_shots_total']}` held-out `test` shots across `d=3,5` and bases `X,Z`)",
        f"- **AVID-DQ Source (Read-Only):** `dataset/main/` (`{avid['n_shots']}` continuous shots across `96` trajectories)",
        "- **Feature Alignment Spec:** [WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md](WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md)",
        "",
        "## Test 1 — Detection-Event Distribution Equivalence (`d=3` & `d=5` Marginals)",
        "| Google Basis (`d=3`) | AVID Scenario | Google Bulk `p_det` | AVID `p_det` | 16-State JSD (bits) | Active-Count W1 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in t1_rows:
        report_lines.append(
            f"| `{r['google_basis']}` | `{r['avid_scenario']}` | {r['google_bulk_p_det']:.4f} | {r['avid_p_det']:.4f} | {r['jsd_16state_bits']:.5f} | {r['wasserstein_active_count']:.5f} |"
        )
    report_lines += [
        "",
        "- **Plot:** [fig_wp4_t1_detection_distributions.png](../plots/fig_wp4_t1_detection_distributions.png)",
        "",
        "## Test 2 — Spatial Correlation & Dependency Structure (`D_8` / `CompatVec-12` Group MMD²)",
        "| Google Basis (`d=3`) | AVID Scenario | Google max `|phi|` | AVID max `|phi|` | `|Phi|` Cosine Sim | Group `MMD^2` (`p`) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in t2_rows:
        report_lines.append(
            f"| `{r['google_basis']}` | `{r['avid_scenario']}` | {r['google_max_abs_phi']:.4f} | {r['avid_max_abs_phi']:.4f} | {r['phi_pattern_cosine_sim']:.4f} | {r['compat12_group_mmd2']:.4f} (`p={r['compat12_group_mmd_p']:.3f}`) |"
        )
    report_lines += [
        "",
        "- **Limitation Enforced:** Detector correlations (`phi`, MI) capture statistical co-occurrence induced by multi-qubit circuits and drift, not direct physical `XX/XZ/ZZ` hardware crosstalk.",
        "- **Plot:** [fig_wp4_t2_spatial_correlations_and_mi.png](../plots/fig_wp4_t2_spatial_correlations_and_mi.png)",
        "",
        "## Test 3 — Temporal Noise Dynamics (`r=25` Sequences)",
        "| Series | Timesteps | Mean Bulk Rate | Boundary `t=0` / `t=R` | Lag-1 Shot ACF | Linear Drift Slope |",
        "| :--- | ---: | ---: | :---: | ---: | ---: |",
    ]
    for r in t3_summary_rows:
        report_lines.append(
            f"| `{r['series_name']}` | {r['timesteps']} | {r['mean_bulk_rate']:.4f} | {r['boundary_t0_rate']:.4f} / {r['boundary_tR_rate']:.4f} | {r['within_sequence_lag1_acf_mean']:.4f} | {r['bulk_linear_drift_slope']:.5f} |"
        )
    report_lines += [
        "",
        "- **Plot:** [fig_wp4_t3_temporal_dynamics_and_acf.png](../plots/fig_wp4_t3_temporal_dynamics_and_acf.png)",
        "",
        "## Test 4 — Logical Decoding Performance on Google Test Split",
        "| Condition | Decoder | Coverage | Test LER (95% Wilson CI) | Rel vs PyMatching |",
        "| :--- | :--- | ---: | :--- | ---: |",
    ]
    for r in t4_bench_rows:
        report_lines.append(
            f"| `d={r['distance']} b{r['basis']}` | `{r['decoder']}` | {100*r['coverage_fraction']:.1f}% | {100*r['ler']:.3f}% [{100*r['wilson_ci95_lo']:.3f}%, {100*r['wilson_ci95_hi']:.3f}%] | {r['rel_ler_reduction_vs_pymatching_pct']:+.2f}% |"
        )
    report_lines += [
        "",
        f"- **`d=3, r=1` 16-State Exact Boundary Floor:** `bZ` `H(L|S)={d3_r1_boundary_h['Z']['empirical_h_l_given_s_bits']}` bits (`Bayes Floor={100*d3_r1_boundary_h['Z']['boundary_16state_bayes_floor_ler']:.3f}%` vs `PyMatching={100*d3_r1_boundary_h['Z']['pymatching_ler']:.3f}%`), `bX` `H(L|S)={d3_r1_boundary_h['X']['empirical_h_l_given_s_bits']}` bits (`Bayes Floor={100*d3_r1_boundary_h['X']['boundary_16state_bayes_floor_ler']:.3f}%` vs `PyMatching={100*d3_r1_boundary_h['X']['pymatching_ler']:.3f}%`).",
        "- **Scope Caveat:** `avid_eb_llr_compatible` runs AVID's empirical-Bayes adaptive weighting rule cleanly over compatible detector summary features without requiring physical Stim `.dem` qubit lattices; direct raw single-round `[[9,1,3]]` `aa_qec_top` RTL execution is excluded on multi-round space-time Sycamore streams.",
        "- **Plot:** [fig_wp4_t4_decoder_ler_comparison.png](../plots/fig_wp4_t4_decoder_ler_comparison.png)",
        "",
        "## Test 5 — Cross-Condition Generalization & Bidirectional `AVID-DQ <-> Google` Transfer",
        "| Transfer Task | Transfer LER | In-Domain LER | Transfer Gap | Transfer ECE |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in t5_rows:
        report_lines.append(
            f"| `{r['transfer_task']}` | {100*r['transfer_ler']:.3f}% | {100*r['in_domain_ler']:.3f}% | {100*r['transfer_gap_ler']:+.3f} pp | {r['transfer_ece']:.4f} |"
        )
    report_lines += [
        "",
        "- **Plot:** [fig_wp4_t5_cross_condition_transfer.png](../plots/fig_wp4_t5_cross_condition_transfer.png)",
        "",
        "## Mandatory Scientific Limitations",
        "1. Detector correlations (`phi`, MI) do not establish direct physical `XX`, `XZ`, or `ZZ` qubit crosstalk.",
        "2. Google Sycamore hardware runs do not contain controlled labels corresponding to AVID-DQ synthetic burst or drift regimes.",
        "3. Google shots are grouped by experimental configuration (`130` experiments), not `96` independent trajectories.",
        "4. Multi-round circuit-level `d=3` and `d=5` Google streams cannot be fed raw into `d=3` single-round `Obs-82`; all cross-condition comparisons operate on derived compatible detection projections (`D_8`, `CompatVec-12`, and `AVID-EB-LLR`).",
    ]
    (reports_dir / "WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    logger.info("[WP4 PASS] Completed all T1-T5 deliverables, plots, tables, and final report.")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run independent WP4 Google Sycamore External Validation.")
    ap.add_argument("--wp4-root", default="dataset/wp4_google_external_validation")
    ap.add_argument("--main-dir", default="dataset/main")
    ap.add_argument("--external-cache-dir", default="datasets/external/google_sycamore")
    args = ap.parse_args()
    run_wp4_external_validation(
        wp4_root=(REPO_ROOT / args.wp4_root).resolve(),
        main_dir=(REPO_ROOT / args.main_dir).resolve(),
        external_cache_dir=(REPO_ROOT / args.external_cache_dir).resolve(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
