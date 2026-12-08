"""Calibration-rule comparison (pre-registered in docs/calibration/RULE_COMPARISON_PREREG.md).
Opt-in:  AVID_RULES=1 [AVID_RULES_REPEATS=100] pytest tests/unit/test_rule_comparison.py -v -s"""
import csv, math, os, pathlib, sys
import numpy as np
import pytest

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
REPEATS = int(os.environ.get("AVID_RULES_REPEATS", 10))
N_LIST = [0, 64, 128, 256, 512]
SEED_LABELS, SEED_WINDOW = 7111, 7222          # fresh, disjoint from earlier runs and Sachin's ranges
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


@pytest.mark.skipif(not RUN, reason="slow; set AVID_RULES=1")
def test_rule_comparison(rtl):
    rows = []
    for fi, (name, theta, kind) in enumerate(FIXTURES):
        J = TBS.joint(theta)
        floor = 100 * np.minimum(J[:, 0], J[:, 1]).sum()
        static = 100 * TBS.ler(theta, rtl(TBS.llrs(TBS.BASE)))
        windows = [TLB.draw_window(theta, W, np.random.default_rng([SEED_WINDOW, fi, r])) for r in range(REPEATS)]
        for rule, fn in RULES.items():
            for n in N_LIST:
                vals = []
                for r in range(REPEATS):
                    lab = TLB.draw_labeled(theta, n, np.random.default_rng([SEED_LABELS, fi, n, r]))
                    vals.append(100 * TBS.ler(theta, rtl(fn(lab, windows[r]))))
                v = np.array(vals)
                worse = int((v > static + HARM_PP).sum())
                lo, hi = wilson(worse, REPEATS)
                rows.append(dict(fixture=name, kind=kind, rule=rule, N=n, repeats=REPEATS,
                                 floor=floor, static=static, mean_ler=v.mean(),
                                 excess_over_floor=v.mean() - floor,
                                 excess_over_static=v.mean() - static,
                                 frac_worse_than_static=worse / REPEATS, wilson_lo=lo, wilson_hi=hi))
                print(f"{name:30s} {rule:9s} N={n:4d} ler={v.mean():6.2f} floor={floor:5.2f} "
                      f"static={static:5.2f} worse-than-static={worse}/{REPEATS}")
    ART.mkdir(exist_ok=True)
    with open(ART / "rule_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # pre-registered disqualification: any single fixture, N=512, excess over static > 0.10 pp
    print("\nVerdicts (single fixtures, N=512, excess over static > %.2f pp => DISQUALIFIED)" % HARM_PP)
    for rule in RULES:
        bad = [r["fixture"] for r in rows if r["rule"] == rule and r["kind"] == "single"
               and r["N"] == 512 and r["excess_over_static"] > HARM_PP]
        print(f"  {rule:9s}: {'DISQUALIFIED on ' + str(bad) if bad else 'qualifies'}")