"""Gate G3: does labeled calibration help on alias bursts it was NOT designed on?  (real RTL, osd_mode=1, K=3)

Design set (used to build the study): Z3 and Z4Z5 bursts (both at syndrome 0x4).
Held-out set: every other alias burst, i.e. each mechanism whose syndrome is in AMBIGUOUS
(0x1, 0x2, 0x4, 0x8) and which has an opposite-class partner at the same syndrome, minus the design set.
That is 10 bursts: Z0, Z1Z2 (0x1) | Z2, Z5, Z0Z1, Z3Z4 (0x2) | Z6, Z7Z8 (0x4) | Z6Z7, Z8 (0x8).

PRE-REGISTERED (fixed before the run, do not edit after seeing results):
    lambda = 0.5 (frozen, inherited from fit32); N* = 512; W = 4096; burst strength 0.08
    "alias penalty"   : wrong-alias weights cost >= MIN_PENALTY (1.0) points more than the right weights
    "helps" on a burst: at N*, wrong-alias fraction <= WRONG_MAX (0.10)  AND  mean LER(N*) <= mean LER(0) + 0.1
    G3 PASS           : helps on >= PASS_FRAC (0.80) of the held-out bursts that have an alias penalty
                        otherwise: RESTRICT the claim to the design bursts.
The test records the verdict; it does not fail on RESTRICT (a negative result is a result).

Run (repo root).  Slow, so it is opt-in:
    AVID_HELDOUT=1 AVID_HELDOUT_REPEATS=10 pytest tests/unit/test_heldout_aliases.py -v -s    # quick, ~5 min
    AVID_HELDOUT=1 pytest tests/unit/test_heldout_aliases.py -v -s                            # 30 repeats
    AVID_HELDOUT=1 AVID_HELDOUT_REPEATS=100 pytest tests/unit/test_heldout_aliases.py -v -s   # full
Output: tests/unit/artifacts/heldout_aliases.csv
"""
import csv
import os
import time
from pathlib import Path

import numpy as np
import pytest

try:
    from test_burst_sweeps import AMBIGUOUS, BURSTS, LOG, MECH_SYN, NAMES, SUPPORTS, joint, ler, llrs, rtl  # noqa: F401
    from test_label_budget import (LAM, SEED_LABELS, SEED_WINDOW, W, draw_labeled, draw_window,  # noqa: F401
                                   fit_hybrid, fit_repo16, theta_burst)
except ImportError:
    from tests.unit.test_burst_sweeps import AMBIGUOUS, BURSTS, LOG, MECH_SYN, NAMES, SUPPORTS, joint, ler, llrs, rtl  # noqa: F401
    from tests.unit.test_label_budget import (LAM, SEED_LABELS, SEED_WINDOW, W, draw_labeled, draw_window,  # noqa: F401
                                              fit_hybrid, fit_repo16, theta_burst)

# ---- pre-registered constants
N_STAR, N_LIST = 512, [0, 64, 256, 512]
WRONG_MAX, MIN_PENALTY, PASS_FRAC, NEVER_WORSE = 0.10, 1.0, 0.80, 0.1
LAM_PREREG = 0.5
REPEATS = int(os.environ.get("AVID_HELDOUT_REPEATS", 30))
ART = Path(__file__).parent / "artifacts"


def alias_partners():
    """{mechanism k: [mechanisms j with the same syndrome and the opposite logical class]} for aliased syndromes."""
    cls = lambda m: int(LOG[SUPPORTS[m]])
    return {k: [j for j in range(21) if MECH_SYN[j] == MECH_SYN[k] and cls(j) != cls(k)]
            for k in range(21) if MECH_SYN[k] in AMBIGUOUS}


def heldout_bursts():
    design = set(BURSTS.values())
    return {k: p for k, p in alias_partners().items() if k not in design and p}


def run_heldout(rtl_fn, bursts, n_list=N_LIST, repeats=REPEATS, log=print):
    """Core loop (separated from pytest so it can be smoke-tested). Returns CSV rows."""
    rows = []
    for k, partners in bursts.items():
        theta = theta_burst(k)
        J = joint(theta)
        optimum = 100 * np.minimum(J[:, 0], J[:, 1]).sum()
        right = 100 * ler(theta, rtl_fn(llrs(theta)))
        wrong = max(100 * ler(theta, rtl_fn(llrs(theta_burst(j)))) for j in partners)   # worst aliased partner
        thr = (right + wrong) / 2
        windows = [draw_window(theta, W, np.random.default_rng([SEED_WINDOW, k, rep])) for rep in range(repeats)]
        repo = [100 * ler(theta, rtl_fn(fit_repo16(w))) for w in windows]
        per_n = {}
        for n in n_list:
            vals = [100 * ler(theta, rtl_fn(fit_hybrid(draw_labeled(theta, n, np.random.default_rng([SEED_LABELS, k, n, rep])),
                                                       windows[rep]))) for rep in range(repeats)]
            v = np.asarray(vals)
            per_n[n] = (float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"),
                        float((v > thr).mean()), float(v.min()))
        penalty = wrong - right
        helps = (penalty >= MIN_PENALTY and per_n[N_STAR][2] <= WRONG_MAX
                 and per_n[N_STAR][0] <= per_n[0][0] + NEVER_WORSE)
        for n in n_list:
            m, ci, fw, mn = per_n[n]
            rows.append(dict(burst=NAMES[k], syndrome=hex(MECH_SYN[k]), N=n, repeats=repeats, mean_ler=m, ci95=ci,
                             frac_wrong_alias=fw, repo16_mean=float(np.mean(repo)), optimum=optimum, right=right,
                             wrong=wrong, penalty=penalty, has_penalty=penalty >= MIN_PENALTY,
                             helps_at_Nstar=bool(helps), lam=LAM, min_ler=mn))
        log(f"{NAMES[k]:>6} {hex(MECH_SYN[k]):>4}  right {right:5.2f}  wrong {wrong:5.2f}  penalty {penalty:5.2f} | "
            + "  ".join(f"N={n}: {per_n[n][0]:5.2f} ({per_n[n][2]:.0%} wrong)" for n in n_list)
            + f" | {'HELPS' if helps else ('no penalty' if penalty < MIN_PENALTY else 'does NOT help')}")
    return rows


def verdict(rows):
    last = [r for r in rows if r["N"] == N_STAR]
    pen = [r for r in last if r["has_penalty"]]
    ok = [r for r in pen if r["helps_at_Nstar"]]
    frac = len(ok) / len(pen) if pen else float("nan")
    return ("PASS" if pen and frac >= PASS_FRAC else "RESTRICT"), len(ok), len(pen), len(last)


# ================================================================== tests
def test_lambda_is_frozen():
    assert LAM == LAM_PREREG == 0.5, "lambda must stay at its pre-registered value (0.5)"


def test_heldout_set_is_disjoint_from_design_set_and_complete():
    held = heldout_bursts()
    assert not set(held) & set(BURSTS.values())
    assert sorted(NAMES[k] for k in held) == sorted(["Z0", "Z1Z2", "Z2", "Z5", "Z0Z1", "Z3Z4", "Z6", "Z7Z8", "Z6Z7", "Z8"])
    for k, p in held.items():                                  # every partner shares the syndrome, flips the class
        assert all(MECH_SYN[j] == MECH_SYN[k] and int(LOG[SUPPORTS[j]]) != int(LOG[SUPPORTS[k]]) for j in p)


def test_held_out_uses_separate_random_streams():
    k = next(iter(heldout_bursts()))
    a = draw_labeled(theta_burst(k), 64, np.random.default_rng([SEED_LABELS, k, 64, 0]))
    b = draw_window(theta_burst(k), W, np.random.default_rng([SEED_WINDOW, k, 0]))
    assert SEED_LABELS != SEED_WINDOW and a.sum() == 64 and b.sum() == W


@pytest.mark.skipif(os.environ.get("AVID_HELDOUT") != "1", reason="slow; set AVID_HELDOUT=1")
def test_heldout_label_budget(rtl, capsys):
    t0 = time.time()
    with capsys.disabled():
        print(f"\n=== G3 held-out aliases: {len(heldout_bursts())} bursts, N in {N_LIST}, {REPEATS} repeats, "
              f"W={W}, lambda={LAM} (frozen) ===")
        rows = run_heldout(rtl, heldout_bursts())
    ART.mkdir(exist_ok=True)
    with open(ART / "heldout_aliases.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    v, n_ok, n_pen, n_all = verdict(rows)
    with capsys.disabled():
        print(f"\nG3 verdict: {v}   helps on {n_ok} of {n_pen} held-out bursts with an alias penalty "
              f"({n_all} held out; rule: >= {PASS_FRAC:.0%}) [{time.time()-t0:.0f}s]")
        if v == "RESTRICT":
            print("-> restrict the calibration claim to the design bursts (Z3, Z4Z5) and say so in the paper")
    assert min(r["min_ler"] for r in rows) >= min(r["optimum"] for r in rows) - 1e-6   # nothing beats the Bayes floor
