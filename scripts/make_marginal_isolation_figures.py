import ast, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "unit")]
OUT = ROOT / "figures" / "07_logical_oracle_calibration"
OUT.mkdir(parents=True, exist_ok=True)

import simulation.reference.noise_model.coset_oracle as co
from simulation.reference.noise_model.joint_dp_likelihood import (
    compute_joint_syndrome_distribution_dp as dp16)

SYN = [f"0x{s:x}" for s in range(16)]
x = np.arange(16)

# ---------- Figure 1: the joint P(s, l) for S2 and S3 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, name, title in zip(axes, ["S2", "S3"], ["S2: Z4Z5 burst", "S3: Z3 burst"]):
    J = np.asarray(co.oracle_report(co.scenario_theta(name), "X")["joint"]).reshape(16, 2)
    ax.bar(x - 0.2, J[:, 0], 0.4, label="l = 0")
    ax.bar(x + 0.2, J[:, 1], 0.4, label="l = 1")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(SYN, rotation=90)
    ax.set_title(title); ax.set_xlabel("syndrome s"); ax.legend()
axes[0].set_ylabel("P(s, l)  (log scale)")
fig.suptitle("Exact joint distribution P(s, l): 0x4 has the same total, opposite class split")
fig.tight_layout(); fig.savefig(OUT / "fig_joint_P_s_l.png", dpi=200); plt.close(fig)

# ---------- Figure 2: sum over l vs the independent 16-state DP ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 7), gridspec_kw={"height_ratios": [2, 1]})
for col, name in enumerate(["S2", "S3"]):
    theta = co.scenario_theta(name)
    J = np.asarray(co.oracle_report(theta, "X")["joint"]).reshape(16, 2)
    marg = J.sum(axis=1)
    p16 = np.asarray(dp16(theta), dtype=float).ravel()
    a = axes[0, col]
    a.bar(x - 0.2, p16, 0.4, label="16-state DP  P(s)")
    a.bar(x + 0.2, marg, 0.4, label="oracle: sum over l of P(s, l)")
    a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels(SYN, rotation=90)
    a.set_title(name); a.legend(); a.set_ylabel("probability")
    b = axes[1, col]
    b.bar(x, np.maximum(np.abs(marg - p16), 1e-18))
    b.axhline(1e-12, color="red", ls="--", label="test tolerance 1e-12")
    b.set_yscale("log"); b.set_xticks(x); b.set_xticklabels(SYN, rotation=90)
    b.set_ylabel("|difference|"); b.legend()
fig.suptitle("Marginal check: oracle summed over l equals the independent 16-state P(s)")
fig.tight_layout(); fig.savefig(OUT / "fig_marginal_vs_16state.png", dpi=200); plt.close(fig)

# ---------- Figure 3: oracle-import scan ----------
SKIP = {".git", "__pycache__", "node_modules", "build", "obj_dir", "venv", ".venv"}
scanned, offenders, allowed = 0, [], 0
for p in ROOT.rglob("*.py"):
    rel = p.relative_to(ROOT)
    if set(rel.parts) & SKIP or p.name == "coset_oracle.py":
        continue
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    hit = any(
        (isinstance(n, ast.Import) and any("coset_oracle" in a.name for a in n.names)) or
        (isinstance(n, ast.ImportFrom) and ("coset_oracle" in (n.module or "")
                                            or any(a.name == "coset_oracle" for a in n.names)))
        for n in ast.walk(tree))
    if rel.parts[0] in {"tests", "scripts"}:
        allowed += hit
    else:
        scanned += 1; offenders += [str(rel)] if hit else []
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["decoder / estimator /\nlayer3 files scanned", "files importing\nthe oracle"],
       [scanned, len(offenders)], color=["#4c78a8", "#e45756"])
ax.set_title(f"Oracle-import scan (tests/scripts that import it: {allowed}, allowed)")
for i, v in enumerate([scanned, len(offenders)]):
    ax.text(i, v, str(v), ha="center", va="bottom")
fig.tight_layout(); fig.savefig(OUT / "fig_isolation_import_scan.png", dpi=200); plt.close(fig)

# ---------- Figure 4: leakage audit, invariance vs positive control ----------
import test_label_budget as TLB
k = TLB.BURSTS["Z4Z5 burst"]
theta = TLB.theta_burst(k)
lab = TLB.draw_labeled(theta, 512, np.random.default_rng([TLB.SEED_LABELS, k, 512, 0]))
win = TLB.draw_window(theta, TLB.W, np.random.default_rng([TLB.SEED_WINDOW, k, 0]))

def flat(o):
    try:
        return np.concatenate([np.asarray(v, dtype=float).ravel()
                               for v in (o if isinstance(o, (tuple, list)) else [o])])
    except Exception:
        return np.asarray(o, dtype=float).ravel()

base = flat(TLB.fit_hybrid(lab, win, 0.5))
same = flat(TLB.fit_hybrid(np.copy(lab), np.copy(win), 0.5))
swapped_lab = np.asarray(lab).copy()
swapped_lab = swapped_lab[:, ::-1] if swapped_lab.ndim == 2 else swapped_lab
swap = flat(TLB.fit_hybrid(swapped_lab, win, 0.5))
vals = [np.abs(same - base).max(), np.abs(swap - base).max()]
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["same counts\n(must be 0)", "labels swapped\n(control: must be > 0)"],
       [max(v, 1e-18) for v in vals], color=["#54a24b", "#e45756"])
ax.set_yscale("log"); ax.set_ylabel("max |change in fitted output|")
ax.set_title("Leakage audit: invariance and positive control")
fig.tight_layout(); fig.savefig(OUT / "fig_isolation_control.png", dpi=200); plt.close(fig)
print("wrote 4 figures to", OUT)