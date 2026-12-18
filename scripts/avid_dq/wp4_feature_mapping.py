"""Google Sycamore <-> AVID-DQ compatible feature mapping and statistical comparison primitives."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist


def unpack_4bit_le(vals: np.ndarray) -> np.ndarray:
    """Unpack integer 4-bit syndromes (N,) into binary (N, 4) LSB-first array."""
    v = np.asarray(vals, dtype=np.int32).ravel()
    return np.column_stack([(v >> b) & 1 for b in range(4)]).astype(np.uint8)


def extract_avid_detection_events(
    shots_csv: Path,
    truth_csv: Optional[Path] = None,
    block_rounds: int = 25,
) -> Dict[str, Any]:
    """Read AVID-DQ inference shots (and optional truth labels) cleanly without mutating files.

    Computes consecutive-round temporal detection events:
      d_x(r) = s_x(r) ^ s_x_prev(r),   d_z(r) = s_z(r) ^ s_z_prev(r)
    for valid rounds r > 0, plus non-overlapping `block_rounds`-round trajectory blocks
    producing `CompatVec-12` dimensionless summaries compatible with Google Sycamore shots.
    """
    sx: List[int] = []
    sz: List[int] = []
    sxp: List[int] = []
    szp: List[int] = []
    vx: List[int] = []
    vz: List[int] = []
    r_idx: List[int] = []
    scens: List[str] = []
    parts: List[str] = []
    tids: List[str] = []

    with open(shots_csv, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sx.append(int(row["s_x"]))
            sz.append(int(row["s_z"]))
            sxp.append(int(row["s_x_prev"]))
            szp.append(int(row["s_z_prev"]))
            vx.append(int(row["valid_x"]))
            vz.append(int(row["valid_z"]))
            r_idx.append(int(row["round_idx"]))
            scens.append(row["noise_scenario"])
            parts.append(row["partition"])
            tids.append(row["trajectory_id"])

    sx_arr = np.asarray(sx, dtype=np.int32)
    sz_arr = np.asarray(sz, dtype=np.int32)
    sxp_arr = np.asarray(sxp, dtype=np.int32)
    szp_arr = np.asarray(szp, dtype=np.int32)
    vx_arr = np.asarray(vx, dtype=np.uint8)
    vz_arr = np.asarray(vz, dtype=np.uint8)
    r_arr = np.asarray(r_idx, dtype=np.int32)

    valid_det = (vx_arr == 1) & (vz_arr == 1) & (r_arr > 0)
    dx_int = (sx_arr ^ sxp_arr) & 0xF
    dz_int = (sz_arr ^ szp_arr) & 0xF
    dx_bits = unpack_4bit_le(dx_int)
    dz_bits = unpack_4bit_le(dz_int)
    d8_bits = np.hstack([dx_bits, dz_bits])  # (N, 8): [DX0..3, DZ0..3]

    lz_arr = None
    lx_arr = None
    if truth_csv is not None and truth_csv.is_file():
        lz_list: List[int] = []
        lx_list: List[int] = []
        with open(truth_csv, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                lz_list.append(int(row["logical_z"]))
                lx_list.append(int(row["logical_x"]))
        lz_arr = np.asarray(lz_list, dtype=np.uint8)
        lx_arr = np.asarray(lx_list, dtype=np.uint8)

    # Group into consecutive `block_rounds` windows per trajectory for Test 3 & CompatVec-12
    compat12_list: List[np.ndarray] = []
    block_meta: List[Dict[str, Any]] = []
    round_density_blocks_by_scen: Dict[str, List[np.ndarray]] = {}
    unique_tids = sorted(set(tids))
    tid_np = np.asarray(tids)
    scen_np = np.asarray(scens)
    part_np = np.asarray(parts)

    for tid in unique_tids:
        m = tid_np == tid
        sc = str(scen_np[m][0])
        pt = str(part_np[m][0])
        d8_t = d8_bits[m].astype(np.float64)
        v_t = valid_det[m]
        n_t = len(d8_t)
        # Take non-overlapping blocks starting after round 1
        for start in range(1, n_t - block_rounds + 1, block_rounds * 4):
            sl_v = v_t[start : start + block_rounds]
            if np.sum(sl_v) < block_rounds - 2:
                continue
            blk = d8_t[start : start + block_rounds]  # (block_rounds, 8)
            dens_t = np.mean(blk, axis=1)  # (block_rounds,)
            round_density_blocks_by_scen.setdefault(sc, []).append(dens_t)
            feat12 = compute_compat12_from_round_matrix(blk)
            compat12_list.append(feat12)
            # Logical flip parity over the window (when truth exists)
            blk_lz = int(np.bitwise_xor.reduce(lz_arr[m][start : start + block_rounds])) if lz_arr is not None else 0
            blk_lx = int(np.bitwise_xor.reduce(lx_arr[m][start : start + block_rounds])) if lx_arr is not None else 0
            block_meta.append({
                "trajectory_id": tid,
                "noise_scenario": sc,
                "partition": pt,
                "logical_z_parity": blk_lz,
                "logical_x_parity": blk_lx,
            })

    return {
        "n_shots": len(sx_arr),
        "valid_det_mask": valid_det,
        "dx_int": dx_int,
        "dz_int": dz_int,
        "sx_int": sx_arr,
        "sz_int": sz_arr,
        "d8_bits": d8_bits,
        "scenarios": scen_np,
        "partitions": part_np,
        "trajectories": tid_np,
        "logical_z": lz_arr,
        "logical_x": lx_arr,
        "compat12": np.vstack(compat12_list) if compat12_list else np.zeros((0, 12), dtype=np.float64),
        "block_meta": block_meta,
        "round_density_blocks_by_scen": {
            k: np.vstack(v) for k, v in round_density_blocks_by_scen.items() if v
        },
    }


def compute_compat12_from_round_matrix(rounds_mat: np.ndarray) -> np.ndarray:
    """Compute dimensionless 12-D summary vector from a single sequence (T x W) binary array."""
    T, W = rounds_mat.shape
    dens_t = np.mean(rounds_mat, axis=1)
    mean_all = float(np.mean(dens_t))
    bnd0 = float(dens_t[0])
    bndR = float(dens_t[-1])
    bulk = dens_t[1:-1] if T > 2 else dens_t
    bulk_mean = float(np.mean(bulk))
    bnd_excess = 0.5 * (bnd0 + bndR) - bulk_mean
    var_round = float(np.var(dens_t))

    # Max active pair co-occurrence inside bulk
    if T > 2 and W >= 2:
        M = rounds_mat[1:-1] if T > 2 else rounds_mat
        col_m = np.mean(M, axis=0)
        co = (M.T @ M) / float(len(M)) - np.outer(col_m, col_m)
        np.fill_diagonal(co, 0.0)
        max_cov_abs = float(np.max(np.abs(co)))
    else:
        max_cov_abs = 0.0

    # Lag-1 autocorrelation along round axis
    if T >= 4 and float(np.var(dens_t)) > 1e-12:
        xc = dens_t - np.mean(dens_t)
        acf1 = float(np.dot(xc[:-1], xc[1:]) / max(1e-12, float(np.dot(xc, xc))))
    else:
        acf1 = 0.0

    # Linear drift slope over timesteps
    if T >= 3:
        t_idx = np.linspace(-1.0, 1.0, T)
        slope = float(np.dot(t_idx, dens_t - mean_all) / max(1e-12, float(np.dot(t_idx, t_idx))))
    else:
        slope = 0.0

    # Shannon entropy of active-check fraction quantized into 6 bins + nonzero/heavy rates
    probs, _ = np.histogram(dens_t, bins=np.linspace(0.0, 1.0, 7))
    p = probs.astype(np.float64) / max(1.0, float(np.sum(probs)))
    nz = p > 1e-12
    ent = float(-np.sum(p[nz] * np.log2(p[nz])))
    nonzero_frac = float(np.mean(np.sum(rounds_mat, axis=1) > 0))
    heavy_frac = float(np.mean(np.sum(rounds_mat, axis=1) >= 2))

    return np.array(
        [mean_all, bnd0, bndR, bulk_mean, bnd_excess, var_round, max_cov_abs, acf1, slope, ent, nonzero_frac, heavy_frac],
        dtype=np.float64,
    )


def build_google_round_masks(time_steps: int, width: int, round_widths: Sequence[int]) -> np.ndarray:
    """Return boolean mask (time_steps, width) marking real unpadded detector slots."""
    mask = np.zeros((time_steps, width), dtype=bool)
    for t in range(time_steps):
        rw = int(round_widths[t])
        mask[t, :rw] = True
    return mask


def extract_google_batch_matrices(
    syndrome_list: Sequence[Sequence[int]],
    time_steps: int,
    width: int,
    round_widths: Sequence[int],
) -> Dict[str, Any]:
    """Vectorized extraction of Google detection events + CompatVec-12 + decoder features.

    Strictly operates on `syndrome` detection events with zero access to `label`, `pymatching`,
    `correlated_matching`, or `tensor_network`.
    """
    n = len(syndrome_list)
    raw = np.asarray(syndrome_list, dtype=np.uint8).reshape(n, time_steps, width)
    rw = [int(x) for x in round_widths]

    bnd0 = raw[:, 0, : rw[0]]  # (N, w0) -> 4 for d=3, 12 for d=5
    bndR = raw[:, -1, : rw[-1]]  # (N, wR) -> 4 for d=3, 12 for d=5

    if time_steps >= 3:
        bulk_w = rw[1]
        bulk = raw[:, 1:-1, :bulk_w]  # (N, R-1, w_bulk)
    else:
        bulk_w = rw[0]
        bulk = raw[:, :, :bulk_w]

    # Per-timestep normalized density across shots -> (N, time_steps)
    dens_per_shot_t = np.zeros((n, time_steps), dtype=np.float64)
    for t in range(time_steps):
        dens_per_shot_t[:, t] = np.mean(raw[:, t, : rw[t]], axis=1)

    # Vectorized 12-D CompatVec matching compute_compat12_from_round_matrix semantics
    mean_all = np.mean(dens_per_shot_t, axis=1)
    d_b0 = dens_per_shot_t[:, 0]
    d_bR = dens_per_shot_t[:, -1]
    d_bulk = np.mean(dens_per_shot_t[:, 1:-1], axis=1) if time_steps > 2 else mean_all
    d_excess = 0.5 * (d_b0 + d_bR) - d_bulk
    d_var = np.var(dens_per_shot_t, axis=1)

    # Sample-free within-shot bulk spatial dispersion proxy & temporal lag-1 repeatability
    if bulk.shape[1] >= 2:
        # Mean spatial pair co-activation across bulk rounds
        b_cnt = np.sum(bulk, axis=2)  # (N, T_bulk)
        pair_rate = np.mean((b_cnt * (b_cnt - 1)) / max(1.0, float(bulk_w * (bulk_w - 1))), axis=1)
        # Same-detector consecutive-round repeat fraction (reset / readout / leakage repeat signature)
        repeat_rate = np.mean(bulk[:, :-1, :] & bulk[:, 1:, :], axis=(1, 2))
    else:
        pair_rate = np.zeros(n, dtype=np.float64)
        repeat_rate = np.mean(bnd0 & bndR, axis=1) if bnd0.shape[1] == bndR.shape[1] else np.zeros(n, dtype=np.float64)

    if time_steps >= 3:
        t_idx = np.linspace(-1.0, 1.0, time_steps)
        denom_t = max(1e-12, float(np.dot(t_idx, t_idx)))
        slope = ((dens_per_shot_t - mean_all[:, None]) @ t_idx) / denom_t
    else:
        slope = np.zeros(n, dtype=np.float64)

    total_active = np.sum(raw, axis=(1, 2)) / float(max(1, sum(rw)))
    nonzero_frac = np.mean((np.sum(raw, axis=2) > 0), axis=1)
    heavy_frac = np.mean((np.sum(raw, axis=2) >= 2), axis=1)

    compat12 = np.column_stack([
        mean_all, d_b0, d_bR, d_bulk, d_excess, d_var,
        pair_rate, repeat_rate, slope, total_active, nonzero_frac, heavy_frac,
    ]).astype(np.float64)

    # Build adaptive decoder feature matrix X_dec cleanly:
    # Combines CompatVec-12 + first-4/last-4/pooled boundary channels + temporal diffs + spatial active fractions
    bnd0_q4 = _pool_to_k_channels(bnd0, k=4)
    bndR_q4 = _pool_to_k_channels(bndR, k=4)
    bulk_q8 = _pool_to_k_channels(np.mean(bulk, axis=1), k=8)
    # Quadrant/channel xor parity indicators (captures topological oddness along boundaries)
    parity_all = (np.sum(raw, axis=(1, 2)) & 1).astype(np.float64)
    parity_bnd0 = (np.sum(bnd0, axis=1) & 1).astype(np.float64)
    parity_bndR = (np.sum(bndR, axis=1) & 1).astype(np.float64)

    X_dec = np.column_stack([
        compat12,
        bnd0_q4,
        bndR_q4,
        bulk_q8,
        parity_all,
        parity_bnd0,
        parity_bndR,
    ]).astype(np.float64)

    return {
        "raw": raw,
        "bnd0": bnd0,
        "bndR": bndR,
        "bulk": bulk,
        "dens_per_shot_t": dens_per_shot_t,
        "compat12": compat12,
        "X_dec": X_dec,
    }


def _pool_to_k_channels(mat: np.ndarray, k: int) -> np.ndarray:
    """Deterministically bin columns of (N, W) binary/float matrix into k pooled groups."""
    n, w = mat.shape
    if w == k:
        return mat.astype(np.float64)
    out = np.zeros((n, k), dtype=np.float64)
    edges = np.linspace(0, w, k + 1, dtype=int)
    for j in range(k):
        a, b = int(edges[j]), int(edges[j + 1])
        if b > a:
            out[:, j] = np.mean(mat[:, a:b], axis=1)
        else:
            out[:, j] = mat[:, min(a, w - 1)]
    return out


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> float:
    pa = np.maximum(np.asarray(p, dtype=np.float64), eps)
    qa = np.maximum(np.asarray(q, dtype=np.float64), eps)
    pa /= np.sum(pa)
    qa /= np.sum(qa)
    return float(np.sum(pa * np.log2(pa / qa)))


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    pa = pa / max(eps, float(np.sum(pa)))
    qa = qa / max(eps, float(np.sum(qa)))
    m = 0.5 * (pa + qa)
    def _kl(a, b):
        mask = a > eps
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))
    return max(0.0, 0.5 * (_kl(pa, m) + _kl(qa, m)))


def binary_phi_and_mi(B: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (D x D) Pearson/Phi, mutual information (nats), and covariance for binary B."""
    n, d = B.shape
    Bf = B.astype(np.float64)
    Xc = Bf - np.mean(Bf, axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / float(max(1, n - 1))
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    phi = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    np.fill_diagonal(phi, 1.0)

    mi = np.zeros((d, d), dtype=np.float64)
    B_u8 = (B > 0).astype(np.int64)
    p1 = np.mean(B_u8, axis=0)
    for i in range(d):
        for j in range(i, d):
            joint = np.bincount(2 * B_u8[:, i] + B_u8[:, j], minlength=4).astype(np.float64) / float(max(1, n))
            px = (1.0 - p1[i], p1[i])
            py = (1.0 - p1[j], p1[j])
            val = 0.0
            for a in (0, 1):
                for b in (0, 1):
                    pxy = joint[2 * a + b]
                    if pxy > 1e-15 and px[a] > 1e-15 and py[b] > 1e-15:
                        val += pxy * math.log(pxy / (px[a] * py[b]))
            mi[i, j] = mi[j, i] = max(0.0, val)
    return phi, mi, cov


def mmd2_permutation(X: np.ndarray, Y: np.ndarray, n_perm: int = 199, seed: int = 2026) -> Tuple[float, float]:
    """Unbiased RBF kernel MMD^2 and permutation p-value between X (n x d) and Y (m x d)."""
    nx, ny = len(X), len(Y)
    if nx < 2 or ny < 2:
        return 0.0, 1.0
    Z = np.vstack([X, Y])
    dmat = cdist(Z, Z, metric="euclidean")
    med = float(np.median(dmat[dmat > 0])) if np.any(dmat > 0) else 1.0
    K = np.exp(- (dmat ** 2) / max(1e-12, 2.0 * med * med))

    def _mmd(ix: np.ndarray, iy: np.ndarray) -> float:
        kxx = K[np.ix_(ix, ix)]
        kyy = K[np.ix_(iy, iy)]
        kxy = K[np.ix_(ix, iy)]
        return float(
            (np.sum(kxx) - np.trace(kxx)) / max(1, len(ix) * (len(ix) - 1))
            + (np.sum(kyy) - np.trace(kyy)) / max(1, len(iy) * (len(iy) - 1))
            - 2.0 * float(np.mean(kxy))
        )

    idx = np.arange(nx + ny)
    obs = _mmd(idx[:nx], idx[nx:])
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(idx)
        if _mmd(perm[:nx], perm[nx:]) >= obs - 1e-12:
            ge += 1
    return float(obs), float(ge + 1) / float(n_perm + 1)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    h = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, c - h), min(1.0, c + h)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(yt))
    for i in range(n_bins):
        m = (yp >= edges[i]) & (yp < edges[i + 1] if i < n_bins - 1 else yp <= edges[i + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (float(cnt) / float(n)) * abs(float(np.mean(yt[m])) - float(np.mean(yp[m])))
    return float(ece)


def mcnemar_exact_or_chi2(pred_a: np.ndarray, pred_b: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
    err_a = (np.asarray(pred_a) != np.asarray(y_true))
    err_b = (np.asarray(pred_b) != np.asarray(y_true))
    n01 = int(np.sum((~err_a) & err_b))   # A right, B wrong
    n10 = int(np.sum(err_a & (~err_b)))   # A wrong, B right
    tot = n01 + n10
    if tot == 0:
        return {"n01_a_better": n01, "n10_b_better": n10, "p_value": 1.0}
    p_val = float(stats.binomtest(n01, tot, 0.5, alternative="two-sided").pvalue)
    return {"n01_a_better": n01, "n10_b_better": n10, "p_value": p_val}
