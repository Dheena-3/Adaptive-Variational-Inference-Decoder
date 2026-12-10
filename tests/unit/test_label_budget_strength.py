"""L13: does the label budget depend on the burst strength?  Finite N, real RTL (osd_mode=1, K=3).

The existing strength sweep in test_burst_sweeps.py uses EXACT 32-bin counts (the N -> infinity limit).
This test redoes it with a finite labeled budget: burst p in STRENGTHS, N in N_LIST, random windows and labels.
Bursts: Z3 (single; the hybrid fit is right by prior) and Z4Z5 (pair; the hybrid fit is wrong without labels).
lambda = 0.5, W = 4096, seeds as in test_label_budget.py (separate streams for window and labels).

Opt-in:   AVID_STRENGTH=1 pytest tests/unit/test_label_budget_strength.py -v -s
Options:  AVID_STRENGTH_REPEATS=30 (default).   Output: tests/unit/artifacts/label_budget_strength.csv
Columns:  gap_to_opt = mean LER - Bayes optimum; frac_wrong_alias with its Wilson 95% interval; has_penalty tells you
          whether 'right' and 'wrong' weights even differ by >= 1 point at that strength (at weak bursts they may not).
"""
import csv
import os
import time
from pathlib import Path

import numpy as np
import pytest

try:
    from test_burst_sweeps import AMBIGUOUS, BASE, LOG, MECH_SYN, NAMES, SUPPORTS, joint, ler, llrs, rtl  # noqa: F401
    from test_label_budget import LAM, SEED_LABELS, SEED_WINDOW, W, draw_labeled, draw_window, fit_hybrid, fit_repo16
except ImportError:
    from tests.unit.test_burst_sweeps import AMBIGUOUS, BASE, LOG, MECH_SYN, NAMES, SUPPORTS, joint, ler, llrs, rtl  # noqa: F401
    from tests.unit.test_label_budget import LAM, SEED_LABELS, SEED_WINDOW, W, draw_labeled, draw_window, fit_hybrid, fit_repo16

STRENGTHS = [0.04, 0.06, 0.08, 0.12, 0.16, 0.20]
N_LIST = [0, 64, 256, 512, 1024]
BURSTS = ["Z3", "Z4Z5"]
WRONG_MAX, MIN_PENALTY = 0.10, 1.0
REPEATS = int(os.environ.get("AVID_STRENGTH_REPEATS", 30))
ART = Path(__file__).parent / "artifacts"


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def theta_at(k, p):
    t = np.array(BASE, dtype=float).copy(); t[k] = p
    return t


def partners_of(k):
    cls = lambda m: int(LOG[SUPPORTS[m]])
    return [j for j in range(21) if MECH_SYN[j] == MECH_SYN[k] and cls(j) != cls(k)]


def run_strength(rtl_fn, bursts=BURSTS, strengths=STRENGTHS, n_list=N_LIST, repeats=REPEATS, log=print):
    rows = []
    for name in bursts:
        k = NAMES.index(name); parts = partners_of(k)
        for p in strengths:
            theta = theta_at(k, p); J = joint(theta); opt = 100 * np.minimum(J[:, 0], J[:, 1]).sum()
            right = 100 * ler(theta, rtl_fn(llrs(theta)))
            wrong = max(100 * ler(theta, rtl_fn(llrs(theta_at(j, p)))) for j in parts)
            thr = (right + wrong) / 2
            pk = int(round(p * 1000))
            windows = [draw_window(theta, W, np.random.default_rng([SEED_WINDOW, k, pk, rep])) for rep in range(repeats)]
            repo = float(np.mean([100 * ler(theta, rtl_fn(fit_repo16(w))) for w in windows]))
            line = f"{name:>5} p={p:.2f} opt {opt:5.2f} right {right:5.2f} wrong {wrong:5.2f} |"
            for n in n_list:
                v = np.array([100 * ler(theta, rtl_fn(fit_hybrid(
                    draw_labeled(theta, n, np.random.default_rng([SEED_LABELS, k, pk, n, rep])), windows[rep])))
                    for rep in range(repeats)])
                kw = int((v > thr).sum()); lo, hi = wilson(kw, repeats)
                rows.append(dict(burst=name, p=p, N=n, repeats=repeats, mean_ler=float(v.mean()),
                                 ci95=float(1.96 * v.std(ddof=1) / np.sqrt(repeats)) if repeats > 1 else float("nan"),
                                 gap_to_opt=float(v.mean() - opt), frac_wrong_alias=kw / repeats, wrong_lo=lo, wrong_hi=hi,
                                 repo16_mean=repo, optimum=opt, right=right, wrong=wrong, penalty=wrong - right,
                                 has_penalty=(wrong - right) >= MIN_PENALTY, min_ler=float(v.min()), lam=LAM))
                line += f" N={n}: {v.mean():5.2f} ({kw/repeats:.0%})"
            log(line + f" | repo16 {repo:5.2f}")
    return rows


def n_star(rows):
    """Smallest N with wrong-alias fraction <= WRONG_MAX, per (burst, p) that has an alias penalty."""
    out = {}
    for name in dict.fromkeys(r["burst"] for r in rows):
        for p in dict.fromkeys(r["p"] for r in rows if r["burst"] == name):
            rs = sorted([r for r in rows if r["burst"] == name and r["p"] == p], key=lambda r: r["N"])
            if not rs[0]["has_penalty"]:
                out[(name, p)] = "no alias penalty"
                continue
            ok = [r["N"] for r in rs if r["frac_wrong_alias"] <= WRONG_MAX]
            out[(name, p)] = (min(ok) if ok else f">{rs[-1]['N']}")
    return out


@pytest.mark.skipif(os.environ.get("AVID_STRENGTH") != "1", reason="slow; set AVID_STRENGTH=1")
def test_label_budget_vs_strength(rtl, capsys):
    t0 = time.time()
    with capsys.disabled():
        print(f"\n=== label budget vs burst strength: {BURSTS}, p in {STRENGTHS}, N in {N_LIST}, {REPEATS} repeats, lambda={LAM} ===")
        rows = run_strength(rtl)
    ART.mkdir(exist_ok=True)
    with open(ART / "label_budget_strength.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    with capsys.disabled():
        print("\nsmallest N with wrong-alias fraction <= 10% (per burst and strength):")
        for (name, p), v in n_star(rows).items():
            print(f"  {name:>5} p={p:.2f}: {v}")
        print(f"[{time.time()-t0:.0f}s]  -> {ART / 'label_budget_strength.csv'}")
    assert min(r["min_ler"] for r in rows) >= min(r["optimum"] for r in rows) - 1e-6
