"""Calibration-rule comparison (pre-registered in docs/calibration/RULE_COMPARISON_PREREG.md).
Opt-in:  AVID_RULES=1 [AVID_RULES_REPEATS=100] pytest tests/unit/test_rule_comparison.py -v -s"""
import csv, math, os, pathlib, sys
import numpy as np
import pytest
try:
    import sachin_avid_model as sm
except ImportError:
    from tests.unit import sachin_avid_model as sm
try:
    import test_label_budget as TLB
    import test_burst_sweeps as TBS
except ImportError:
    from tests.unit import test_label_budget as TLB
    from tests.unit import test_burst_sweeps as TBS
try:
    from test_burst_sweeps import rtl  # noqa: F401  (re-export the fixture so pytest finds it here)
except ImportError:
    from tests.unit.test_burst_sweeps import rtl  # noqa: F401  (re-export the fixture so pytest finds it here)
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verification" / "sachin" / "roadmap" / "scripts"))
from tests.unit.test_sachin_crosscheck import theta as sachin_theta  # his four rate vectors

RUN = os.environ.get("AVID_RULES") == "1"
REPEATS = int(os.environ.get("AVID_RULES_REPEATS", 100))
N_LIST = [0, 64, 128, 256, 512]
SEED_LABELS, SEED_WINDOW = 6111, 6222          # fresh, disjoint from earlier runs and Sachin's ranges
W = TLB.W
HARM_PP = 0.10                                  # pre-registered limit, percentage points
ART = pathlib.Path(__file__).parent / "artifacts"

# (name, theta, kind). kind: "pair" or "single"
FIXTURES = [
    ("Z4Z5 burst", TLB.theta_burst(TBS.BURSTS["Z4Z5 burst"]), "pair"),
    ("Z3 burst", TLB.theta_burst(TBS.BURSTS["Z3 burst"]), "single"),
    ("sachin_correlated_noise", sachin_theta("correlated_noise"), "pair"),
    ("sachin_heldout_multi_pair", sachin_theta("heldout_multi_pair_12_67"), "pair"),
    ("sachin_alias_single_matched", sachin_theta("alias_single_hot_matched"), "single"),
    ("sachin_heldout_alias_single", sachin_theta("heldout_alias_single_08"), "single"),
]

# a rule maps (labeled32, window16) -> weights. Add Sachin's rule here once defined.
RULES = {
    "A_hybrid": lambda lab, win: TLB.fit_hybrid(lab, win),
    "repo16": lambda lab, win: TLB.fit_repo16(win),
}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
def veto_mask(labeled32, static_decision):
    """Sachin's rule, counts only: veto the pair projection at syndrome g when the Wilson 95% upper
    bound of the static fix's failure rate is below 0.5."""
    mask = 0
    for g in range(1, 16):
        n = int(labeled32[g].sum())
        if n == 0:
            continue
        k = int(labeled32[g, 1 - int(static_decision[g])])
        if wilson(k, n)[1] < 0.5:
            mask |= 1 << g
    return mask

M = TBS.M

def llrs_veto(theta, mask):
    """Python analogue of compute_q7_8_llrs; edges whose syndrome bit is in mask skip the pair projection."""
    p = np.clip(np.asarray(theta, float), 1e-6, 0.49)
    llr = np.log((1 - (pe := M.compute_effective_qubit_probs(p))) / pe)
    for idx, (u, v) in enumerate(M.code.zz_edges):
        g = int(M.signatures[M.n_vars + idx])
        if g and (mask >> g) & 1:
            continue
        puv, pu, pv = p[M.n_vars + idx], p[u], p[v]
        pj = puv * (1 - pu) * (1 - pv) + pu * pv * (1 - puv)
        if pj > 0.018:
            half = 0.48 * np.log((1 - pj) / pj)
            llr[u] = min(llr[u], half); llr[v] = min(llr[v], half)
    return np.clip(np.round(llr * 256), 64, 32767).astype(np.int16)


def make_rule_B(static_decision):
    def rule(lab, win):
        h = win / win.sum() * 256
        theta = np.array(M.fit_lbfgs(h, prior_lambda=0.5, max_iter=15)["theta"])
        return llrs_veto(theta, veto_mask(lab, static_decision))
    return rule


def test_veto_port_equals_repo_when_mask_is_zero():
    rng = np.random.default_rng(0)
    for _ in range(25):
        th = rng.uniform(0.005, 0.09, 21)
        assert np.array_equal(llrs_veto(th, 0), M.compute_q7_8_llrs(th)[1])

PARTNER = {"Z4Z5 burst": "Z3 burst", "Z3 burst": "Z4Z5 burst",
           "sachin_correlated_noise": "sachin_alias_single_matched",
           "sachin_alias_single_matched": "sachin_correlated_noise",
           "sachin_heldout_multi_pair": "sachin_heldout_alias_single",
           "sachin_heldout_alias_single": "sachin_heldout_multi_pair"}

@pytest.mark.skipif(not RUN, reason="slow; set AVID_RULES=1")
def test_rule_comparison(rtl):
    sd = [int(TBS.LOG[c]) for c in rtl(TBS.llrs(TBS.BASE))]
    rules = dict(RULES); rules["B_veto"] = make_rule_B(sd)
    th_of = {n: t for n, t, _ in FIXTURES}
    rows = []
    for fi, (name, theta, kind) in enumerate(FIXTURES):
        J = TBS.joint(theta)
        floor = 100 * np.minimum(J[:, 0], J[:, 1]).sum()
        static = 100 * TBS.ler(theta, rtl(TBS.llrs(TBS.BASE)))
        right = 100 * TBS.ler(theta, rtl(TBS.llrs(theta)))
        wrong = 100 * TBS.ler(theta, rtl(TBS.llrs(th_of[PARTNER[name]])))
        thr = (right + wrong) / 2
        windows = [TLB.draw_window(theta, W, np.random.default_rng([SEED_WINDOW, fi, r])) for r in range(REPEATS)]
        for rule, fn in rules.items():
            for n in N_LIST:
                v = np.array([100 * TBS.ler(theta, rtl(fn(
                    TLB.draw_labeled(theta, n, np.random.default_rng([SEED_LABELS, fi, n, r])), windows[r])))
                    for r in range(REPEATS)])
                worse = int((v > static + HARM_PP).sum()); kw = int((v > thr).sum())
                rows.append(dict(fixture=name, kind=kind, rule=rule, N=n, repeats=REPEATS, floor=floor,
                                 static=static, mean_ler=v.mean(), excess_over_floor=v.mean() - floor,
                                 excess_over_static=v.mean() - static, frac_worse_than_static=worse / REPEATS,
                                 wrong_alias=kw / REPEATS, wrong_hi=wilson(kw, REPEATS)[1]))
                print(f"{name:28s} {rule:9s} N={n:4d} ler={v.mean():6.2f} floor={floor:5.2f} "
                      f"wrong={kw}/{REPEATS} worse-than-static={worse}/{REPEATS}")
    ART.mkdir(exist_ok=True)
    with open(ART / "rule_comparison_AB.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nSmallest N with wrong-alias Wilson upper bound <= 10%:")
    for rule in rules:
        for name, _, _ in FIXTURES:
            ok = [r["N"] for r in rows if r["rule"] == rule and r["fixture"] == name and r["wrong_hi"] <= 0.10]
            print(f"  {rule:9s} {name:28s} {min(ok) if ok else '>512'}")
    print("\nVerdicts (single fixtures, N=512, excess over static > %.2f pp => DISQUALIFIED)" % HARM_PP)
    for rule in rules:
        bad = [r["fixture"] for r in rows if r["rule"] == rule and r["kind"] == "single"
               and r["N"] == 512 and r["excess_over_static"] > HARM_PP]
        print(f"  {rule:9s}: {'DISQUALIFIED on ' + str(bad) if bad else 'qualifies'}")

