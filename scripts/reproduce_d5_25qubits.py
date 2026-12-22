#!/usr/bin/env python3
"""Reproducible distance-5 ([[25,1,5]]) 25 hot-qubit scan.

Uses scripts/d5_oracle_check.py's rotated surface-code model (25 singles + 40 NN pairs = 65 mechanisms)
with exact Walsh-Hadamard likelihood (verified against DP to ~1e-16) and analytic gradient
(verified against central finite differences to ~2e-9).

Computes for every hot single qubit q in 0..24 (p_single=0.012, p_pair=0.004, p_hot=0.075):
  - S: static decoder LER (%)
  - P_lam0: unregularized exact-KL pair-only fit LER (%)
  - P_lam0005: Gaussian-regularized (lam=0.005) pair-only fit LER (%)
  - O: Bayes-optimal LER (%)
  - 100*(P - S)/S: relative pair-only change (%)
  - 100*(S - O)/S: relative optimal gain over static (%)
  - recovery: (S - P) / (S - O)
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
import d5_oracle_check as d5


def _fwht(a: np.ndarray) -> np.ndarray:
    h = 1
    out = a.astype(np.float64).copy()
    n = out.shape[0]
    while h < n:
        out = out.reshape(-1, 2, h)
        x = out[:, 0, :].copy()
        y = out[:, 1, :].copy()
        out[:, 0, :] = x + y
        out[:, 1, :] = x - y
        out = out.reshape(n)
        h <<= 1
    return out


def compute_d5_25qubits(
    p_single: float = 0.012,
    p_pair: float = 0.004,
    p_hot: float = 0.075,
    lams: tuple[float, float] = (0.0, 0.005),
) -> list[dict[str, float | int]]:
    code = d5.build(5)
    nchk = code["nchk"]
    n_syn = 1 << nchk
    syns = np.array([st & (n_syn - 1) for st in code["states"]], dtype=np.int64)
    idx_syn = np.arange(n_syn, dtype=np.int64)
    w_syn = np.empty((65, n_syn), dtype=np.float64)
    for m, sy in enumerate(syns):
        x = idx_syn & int(sy)
        par = np.zeros(n_syn, dtype=np.uint8)
        for b in range(nchk):
            par ^= ((x >> b) & 1).astype(np.uint8)
        w_syn[m] = np.where(par == 0, 1.0, -1.0)

    theta_bg = np.array([p_single] * 25 + [p_pair] * 40, dtype=np.float64)
    w_pair = w_syn[25:]
    phi_s = np.prod(1.0 + theta_bg[:25, None] * (w_syn[:25] - 1.0), axis=0)
    j_static = d5.joint(code, theta_bg)
    dec_static = (j_static[:, 1] > j_static[:, 0]).astype(int)

    def _fit_pair_only(p_target: np.ndarray, lam: float) -> np.ndarray:
        def _fg(th_p: np.ndarray) -> tuple[float, np.ndarray]:
            fac = 1.0 + th_p[:, None] * (w_pair - 1.0)
            phi = phi_s * np.prod(fac, axis=0)
            q_ = np.maximum(_fwht(phi) / n_syn, 1e-15)
            nll = -float(np.sum(p_target * np.log(q_)))
            dphi = (_fwht(-(p_target / q_)) / n_syn) * phi
            g = np.sum(dphi[None, :] * ((w_pair - 1.0) / np.maximum(fac, 1e-12)), axis=1)
            if lam > 0.0:
                z = (th_p - p_pair) / 0.01
                nll += lam * float(np.sum(z * z))
                g += lam * 2.0 * z / 0.01
            return nll, g

        res = minimize(
            _fg,
            np.full(40, p_pair),
            method="L-BFGS-B",
            jac=True,
            bounds=[(1e-5, 0.45)] * 40,
            options={"ftol": 1e-14, "gtol": 1e-12},
        )
        th_out = theta_bg.copy()
        th_out[25:] = res.x
        return th_out

    results: list[dict[str, float | int]] = []
    for q in range(25):
        th_true = theta_bg.copy()
        th_true[q] = p_hot
        j_true = d5.joint(code, th_true)
        p_s = np.maximum(j_true.sum(1), 1e-18)
        s_val = float(j_true[np.arange(n_syn), 1 - dec_static].sum())
        o_val = float(j_true.min(1).sum())
        row: dict[str, float | int] = {
            "qubit": q,
            "row": q // 5,
            "col": q % 5,
            "S_pct": 100.0 * s_val,
            "O_pct": 100.0 * o_val,
            "optimal_gain_pct": 100.0 * (s_val - o_val) / s_val,
        }
        for idx_l, lam in enumerate(lams):
            th_p = _fit_pair_only(p_s, lam)
            j_p = d5.joint(code, th_p)
            dec_p = (j_p[:, 1] > j_p[:, 0]).astype(int)
            p_val = float(j_true[np.arange(n_syn), 1 - dec_p].sum())
            tag = "lam0" if idx_l == 0 else "lam0005"
            row[f"P_{tag}_pct"] = 100.0 * p_val
            row[f"pair_change_{tag}_pct"] = 100.0 * (p_val - s_val) / s_val
            row[f"recovery_{tag}"] = (s_val - p_val) / (s_val - o_val)
        results.append(row)
    return results


def write_csv(rows: list[dict[str, float | int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "qubit", "row", "col", "S_pct", "P_lam0_pct", "O_pct",
        "pair_change_lam0_pct", "optimal_gain_pct", "recovery_lam0",
        "P_lam0005_pct", "pair_change_lam0005_pct", "recovery_lam0005",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({
                k: (r[k] if k in ("qubit", "row", "col") else (f"{r[k]:+.6f}" if "change" in k or "recovery" in k else f"{r[k]:.6f}"))
                for k in fields
            })


def write_plot(rows: list[dict[str, float | int]], fig_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_d5")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.7,
        "grid.color": "#dddddd", "grid.linewidth": 0.5,
    })
    qs = np.array([int(r["qubit"]) for r in rows])
    s_arr = np.array([float(r["S_pct"]) for r in rows])
    p0 = np.array([float(r["P_lam0_pct"]) for r in rows])
    o_arr = np.array([float(r["O_pct"]) for r in rows])
    ro = np.array([float(r["optimal_gain_pct"]) for r in rows])
    rp0 = np.array([float(r["pair_change_lam0_pct"]) for r in rows])
    rp_reg = np.array([float(r["pair_change_lam0005_pct"]) for r in rows])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.4), dpi=240, sharex=True)
    ax1.plot(qs, s_arr, "-o", color="#333333", lw=1.2, ms=3.8, label="Static S")
    ax1.plot(qs, p0, "--^", color="#9c3b14", lw=1.2, ms=4.0, label="Pair-only P (lam = 0)")
    ax1.plot(qs, o_arr, "-s", color="#1f5f99", lw=1.2, ms=3.6, label="Optimal O (Bayes floor)")
    ax1.set_ylim(0.925, 1.21)
    ax1.set_ylabel("Logical Error Rate (%)")
    ax1.set_title("Distance-5 ([[25,1,5]]) Hot Single-Qubit Scan (p_bg = 0.012, p_pair = 0.004, p_hot = 0.075)")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", ncol=3, fontsize=7.2, frameon=True, facecolor="white", edgecolor="#cccccc")

    w_bar = 0.36
    ax2.bar(qs - w_bar / 2, ro, width=w_bar, color="#1f5f99", alpha=0.9, label="Optimal gain 100(S−O)/S (1.01–9.56%, med 6.33%)")
    ax2.bar(qs + w_bar / 2, rp0, width=w_bar, color="#9c3b14", alpha=0.9, label="Pair change 100(P−S)/S, lam=0 (max +4.07% at q0, q24)")
    ax2.plot(qs, rp_reg, "k.", ms=4.8, label="Pair change, lam=0.005 (max +0.35%)")
    ax2.axhline(0.0, color="#333333", lw=0.7)
    ax2.axhline(float(np.median(ro)), color="#1f5f99", ls=":", lw=0.85)
    ax2.set_ylim(-0.8, 12.8)
    ax2.set_xticks(qs)
    ax2.set_xticklabels([str(q) for q in qs], fontsize=7)
    ax2.set_xlabel("Hot Single-Qubit Index q (row-major 5×5 grid)")
    ax2.set_ylabel("Relative Change vs S (%)")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-out", type=Path, default=REPO_ROOT / "reports/v3_evidence_report/data/d5_25qubits_comparison.csv")
    ap.add_argument("--fig-out", type=Path, default=REPO_ROOT / "reports/v3_evidence_report/figures/fig_v3_d5_25qubits.png")
    args = ap.parse_args()
    rows = compute_d5_25qubits()
    write_csv(rows, args.csv_out)
    write_plot(rows, args.fig_out)
    ro = [float(r["optimal_gain_pct"]) for r in rows]
    rp0 = [float(r["pair_change_lam0_pct"]) for r in rows]
    rp1 = [float(r["pair_change_lam0005_pct"]) for r in rows]
    print(f"Wrote {len(rows)} rows to {args.csv_out}")
    print(f"Optimal gain 100(S-O)/S: [{min(ro):.3f}%, {max(ro):.3f}%], median {np.median(ro):.3f}%")
    print(f"Pair change lam=0:       [{min(rp0):+.3f}%, {max(rp0):+.3f}%], max|.|={max(abs(x) for x in rp0):.3f}%")
    print(f"Pair change lam=0.005:   [{min(rp1):+.3f}%, {max(rp1):+.3f}%], max|.|={max(abs(x) for x in rp1):.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
