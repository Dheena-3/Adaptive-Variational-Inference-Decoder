#!/usr/bin/env python3
"""Four extra manuscript figures (run after scripts/make_figures.py, from the repo root):

    python3 scripts/make_figures_extra.py [--art tests/unit/artifacts] [--out figures/07_logical_oracle_calibration]

  fig_heldout_aliases.png       G3: ten held-out alias bursts, LER and wrong-alias fraction vs N   (reads heldout_aliases.csv)
  fig_alias_mirror.png          the 0x4 alias: same P(s), opposite class probabilities             (DATA below)
  fig_gap_decomposition.png     gap to the Bayes optimum split into OSD-0 table part / weights part (DATA below)
  fig_decoder_reachability.png  oracle weights vs best searched weights (OSD-0, pure BP) vs Bayes   (DATA below)

DATA below is copied from the printed output of the named tests (they do not write CSVs). If you rerun those
tests and a number changes, edit DATA; the source test is named next to every block.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--art", default=str(ROOT / "tests/unit/artifacts"))
ap.add_argument("--out", default=str(ROOT / "figures/07_logical_oracle_calibration"))
a = ap.parse_args()
ART, OUT = Path(a.art), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)

BAYES = 5.708
SCEN = ["S1 uniform", "S3 Z3 burst", "S2 Z4Z5 burst"]
# test_bayes_gap.py + test_osd_table_floor.py (commit 7dbe1d0): RTL exact LER with oracle weights, osd_mode=1, K=3
ORACLE_W = [5.742, 5.985, 5.862]
TABLE_PART = [0.034, 0.151, 0.032]          # excess that no weights can remove (0x9; 0x9+0xE; 0x9)
WEIGHTS_PART = [0.000, 0.126, 0.122]        # excess that a weight search removes
# test_weight_search.py, AVID_SEARCH_BUDGET=20000, K=3: best LER found
BEST_OSD0 = [5.742, 5.859, 5.740]           # osd_mode=1 (equals the table floor)
BEST_PUREBP = [5.708, 5.708, 5.708]         # osd_mode=0 (pure BP)
# exact fixture values (test_coset_oracle.py): P(0x4) identical in S2 and S3, class probabilities swap
P_S, P_L0_S2 = 0.090946, 0.8243

# ------------------------------------------------------------------ 1. held-out aliases
p = ART / "heldout_aliases.csv"
if p.exists():
    rows = list(csv.DictReader(open(p, newline="")))
    bursts = list(dict.fromkeys(r["burst"] for r in rows))
    Ns = sorted({int(r["N"]) for r in rows})
    is_pair = lambda b: b.count("Z") == 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    x = range(len(Ns))
    for b in bursts:
        rs = sorted([r for r in rows if r["burst"] == b], key=lambda r: int(r["N"]))
        kw = dict(marker="o", lw=1.6, color="tab:red" if is_pair(b) else "tab:blue",
                  ls="-" if is_pair(b) else "--", alpha=0.85)
        ax[0].plot(x, [float(r["mean_ler"]) for r in rs], label=b, **kw)
        ax[1].plot(x, [100 * float(r["frac_wrong_alias"]) for r in rs], **kw)
    r0 = rows[0]
    ax[0].axhline(float(r0["optimum"]), color="k", ls=":", lw=1)
    ax[0].set_ylim(float(r0["optimum"]) - 0.5, None)
    ax[0].text(len(Ns) - 1, float(r0["optimum"]) - 0.22, "Bayes optimum", ha="right", fontsize=8)
    for k in (0, 1):
        ax[k].set_xticks(list(x)); ax[k].set_xticklabels(Ns); ax[k].set_xlabel("labeled shots N")
    ax[0].set_ylabel("exact LER on RTL (%)"); ax[1].set_ylabel("repeats on the wrong alias (%)")
    ax[1].axhline(10, color="gray", ls=":", lw=1); ax[1].text(0, 11, "pre-registered limit 10%", fontsize=8, color="gray")
    ax[0].set_title("Held-out alias bursts (red solid = pair, blue dashed = single)")
    ax[0].legend(fontsize=7, ncol=2); ax[1].set_title(f"G3: {rows[0]['repeats']} repeats, lambda=0.5 frozen")
    fig.tight_layout(); fig.savefig(OUT / "fig_heldout_aliases.png", dpi=150); plt.close(fig)
    print("wrote fig_heldout_aliases.png")
else:
    print("SKIP fig_heldout_aliases.png: heldout_aliases.csv not found (run AVID_HELDOUT=1 pytest tests/unit/test_heldout_aliases.py)")

# ------------------------------------------------------------------ 2. alias mirror at 0x4
fig, ax = plt.subplots(figsize=(5.6, 4))
w = 0.35; xs = np.arange(2)
ax.bar(xs - w / 2, [P_L0_S2, 1 - P_L0_S2], w, label="class 0 (Z4Z5-type)", color="tab:orange")
ax.bar(xs + w / 2, [1 - P_L0_S2, P_L0_S2], w, label="class 1 (Z3-type)", color="tab:blue")
ax.set_xticks(xs); ax.set_xticklabels(["S2: Z4Z5 burst", "S3: Z3 burst"]); ax.set_ylabel("P(logical class | syndrome 0x4)")
ax.set_ylim(0, 1.0); ax.legend(fontsize=8, loc="upper center")
for i, (c0, c1) in enumerate([(P_L0_S2, 1 - P_L0_S2), (1 - P_L0_S2, P_L0_S2)]):
    ax.text(i - w / 2, c0 + 0.02, f"{c0:.4f}", ha="center", fontsize=8); ax.text(i + w / 2, c1 + 0.02, f"{c1:.4f}", ha="center", fontsize=8)
ax.set_title(f"Same P(0x4) = {P_S:.6f}, opposite best decision", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig_alias_mirror.png", dpi=150); plt.close(fig); print("wrote fig_alias_mirror.png")

# ------------------------------------------------------------------ 3. gap decomposition
fig, ax = plt.subplots(figsize=(6, 4))
xs = np.arange(3)
ax.bar(xs, TABLE_PART, color="tab:red", label="OSD-0 table (0x9, 0xE): no weights can fix")
ax.bar(xs, WEIGHTS_PART, bottom=TABLE_PART, color="tab:green", label="weights: a weight search removes it")
for i in range(3):
    ax.text(i, TABLE_PART[i] + WEIGHTS_PART[i] + 0.006, f"{ORACLE_W[i]:.3f}% (gap {ORACLE_W[i]-BAYES:.3f})", ha="center", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(SCEN); ax.set_ylabel("gap to Bayes optimum 5.708% (points)")
ax.set_ylim(0, 0.34); ax.legend(fontsize=7.5, loc="upper left"); ax.set_title("Where the RTL gap to the optimum comes from", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig_gap_decomposition.png", dpi=150); plt.close(fig); print("wrote fig_gap_decomposition.png")

# ------------------------------------------------------------------ 4. reachability
fig, ax = plt.subplots(figsize=(7, 4))
w = 0.2; xs = np.arange(3)
series = [("oracle weights (OSD-0)", ORACLE_W, "tab:gray"), ("best searched weights, OSD-0", BEST_OSD0, "tab:orange"),
          ("best searched weights, pure BP", BEST_PUREBP, "tab:green"), ("Bayes optimum", [BAYES] * 3, "k")]
for j, (lab, v, c) in enumerate(series):
    ax.bar(xs + (j - 1.5) * w, v, w, label=lab, color=c)
    for i, y in enumerate(v):
        ax.text(xs[i] + (j - 1.5) * w, y + 0.01, f"{y:.3f}", ha="center", fontsize=6.5, rotation=90)
ax.set_ylim(5.6, 6.12); ax.set_xticks(xs); ax.set_xticklabels(SCEN); ax.set_ylabel("exact LER on RTL (%), K=3 (axis starts at 5.6)")
ax.legend(fontsize=7.5, loc="upper left"); ax.set_title("What the weights can reach (searched weights know theta: existence result)", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "fig_decoder_reachability.png", dpi=150); plt.close(fig); print("wrote fig_decoder_reachability.png")
