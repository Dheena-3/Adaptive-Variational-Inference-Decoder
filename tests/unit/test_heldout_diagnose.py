"""L5: why do a few repeats stay on the wrong alias even with many labels?  (diagnosis, real RTL)

In the G3 pilot, Z0Z1 had 3 of 30 repeats on the wrong alias at N=256 AND at N=512 (same 6.51 %).  The window
draws are shared across N (seeded by burst and repeat only), so if the SAME repeats fail at every N the
unlabeled window is the suspect, not the label draw.  This test reproduces the exact G3 seeds and prints,
for every wrong repeat: which syndromes the decoder decides differently from the right weights, the labeled
and window counts there, and how far the window is from its expectation (z-score).

Opt-in:   AVID_DIAG=1 pytest tests/unit/test_heldout_diagnose.py -v -s
Options:  AVID_DIAG_BURST=Z0Z1  AVID_DIAG_N=256,512  AVID_DIAG_REPEATS=30  (use the SAME repeats as the run you are explaining)
"""
import os

import numpy as np
import pytest

try:
    from test_burst_sweeps import LOG, NAMES, joint, ler, llrs, rtl  # noqa: F401
    from test_label_budget import SEED_LABELS, SEED_WINDOW, W, draw_labeled, draw_window, fit_hybrid, theta_burst
    from test_heldout_aliases import alias_partners
except ImportError:
    from tests.unit.test_burst_sweeps import LOG, NAMES, joint, ler, llrs, rtl  # noqa: F401
    from tests.unit.test_label_budget import SEED_LABELS, SEED_WINDOW, W, draw_labeled, draw_window, fit_hybrid, theta_burst
    from tests.unit.test_heldout_aliases import alias_partners

BURST = os.environ.get("AVID_DIAG_BURST", "Z0Z1")
N_LIST = [int(x) for x in os.environ.get("AVID_DIAG_N", "256,512").split(",")]
REPEATS = int(os.environ.get("AVID_DIAG_REPEATS", 30))
cls_of = lambda corr: [int(LOG[int(c)]) for c in corr]


def diagnose(rtl_fn, burst=BURST, n_list=N_LIST, repeats=REPEATS, log=print):
    k = NAMES.index(burst); partners = alias_partners()[k]
    theta = theta_burst(k); ps = joint(theta).sum(1)
    right_corr = rtl_fn(llrs(theta)); right_cls = cls_of(right_corr)
    right = 100 * ler(theta, right_corr)
    wrong = max(100 * ler(theta, rtl_fn(llrs(theta_burst(j)))) for j in partners)
    thr = (right + wrong) / 2
    windows = [draw_window(theta, W, np.random.default_rng([SEED_WINDOW, k, rep])) for rep in range(repeats)]
    log(f"{burst}: right {right:.2f}%  wrong {wrong:.2f}%  threshold {thr:.2f}%  repeats {repeats}  N {n_list}")
    bad = {}
    for n in n_list:
        for rep in range(repeats):
            lab = draw_labeled(theta, n, np.random.default_rng([SEED_LABELS, k, n, rep]))
            w_fit = fit_hybrid(lab, windows[rep]); corr = rtl_fn(w_fit); v = 100 * ler(theta, corr)
            if v > thr:
                bad[(n, rep)] = (v, corr, lab, w_fit)
        log(f"  N={n}: wrong repeats {sorted(r for (m, r) in bad if m == n)}")
    persistent = set.intersection(*[{r for (m, r) in bad if m == n} for n in n_list]) if bad else set()
    log(f"  wrong at EVERY N in {n_list}: {sorted(persistent)}  -> "
        + ("same repeats fail at every N: suspect the shared window" if persistent else "no persistent repeats"))
    syn_count = {}
    for (n, rep), (v, corr, lab, w_fit) in sorted(bad.items()):
        diff = [s for s, (a, b) in enumerate(zip(cls_of(corr), right_cls)) if a != b]
        for s in diff:
            syn_count[s] = syn_count.get(s, 0) + 1
        log(f"  N={n} repeat {rep}: LER {v:.2f}%, class differs from the right decision at syndromes {[hex(s) for s in diff]}")
        for s in diff:
            win = windows[rep][s]; exp = W * ps[s]; z = (win - exp) / np.sqrt(exp * (1 - ps[s]))
            log(f"      {hex(s)}: labeled counts class0={lab[s,0]:.0f} class1={lab[s,1]:.0f} | window {win:.0f} vs expected "
                f"{exp:.1f} (z = {z:+.2f})")
        log(f"      fitted weights {[int(x) for x in np.asarray(w_fit)]}  right weights {[int(x) for x in np.asarray(llrs(theta))]}")
    if syn_count:
        s_top = max(syn_count, key=syn_count.get)
        z_all = np.array([(windows[r][s_top] - W * ps[s_top]) / np.sqrt(W * ps[s_top] * (1 - ps[s_top])) for r in range(repeats)])
        z_bad = [(windows[r][s_top] - W * ps[s_top]) / np.sqrt(W * ps[s_top] * (1 - ps[s_top])) for r in sorted(persistent)]
        log(f"  window z-score at {hex(s_top)} over all {repeats} repeats: mean {z_all.mean():+.2f}, sd {z_all.std():.2f}; "
            f"persistent-wrong repeats: {[f'{z:+.2f}' for z in z_bad]}")
    return bad, persistent


@pytest.mark.skipif(os.environ.get("AVID_DIAG") != "1", reason="diagnosis; set AVID_DIAG=1")
def test_diagnose_wrong_alias_repeats(rtl, capsys):
    with capsys.disabled():
        print()
        bad, persistent = diagnose(rtl)
    assert isinstance(bad, dict)          # a diagnosis, not a pass/fail check
