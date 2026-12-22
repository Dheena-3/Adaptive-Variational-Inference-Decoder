"""Metric 5: label flips q=0.03, q withheld from every rule. Opt-in: AVID_RULES_NOISY=1 (smoke run otherwise)."""
import csv, os, pathlib
import numpy as np

try:
    import test_burst_sweeps as TBS, test_label_budget as TLB
    import test_rule_comparison as TRC, test_rule_comparison_full as TRF
    from test_burst_sweeps import rtl  # noqa: F401
except ImportError:
    from tests.unit import test_burst_sweeps as TBS, test_label_budget as TLB
    from tests.unit import test_rule_comparison as TRC, test_rule_comparison_full as TRF
    from tests.unit.test_burst_sweeps import rtl  # noqa: F401

RUN = os.environ.get("AVID_RULES_NOISY") == "1"
REPEATS = int(os.environ.get("AVID_RULES_REPEATS", 100 if RUN else 2))
Q = 0.03
N_LIST = [256, 512, 1024]
ART = pathlib.Path(__file__).parent / "artifacts"


def flip(lab, q, rng):
    out = lab.copy()
    for s in range(16):
        for l in (0, 1):
            k = rng.binomial(int(lab[s, l]), q)
            out[s, l] -= k
            out[s, 1 - l] += k
    return out


def test_rule_comparison_noisy(rtl):
    sd = [int(TBS.LOG[c]) for c in rtl(TBS.llrs(TBS.BASE))]
    rules = dict(TRC.RULES); rules["B_veto"] = TRC.make_rule_B(sd)
    static_w = rtl(TBS.llrs(TBS.BASE))
    rows = []
    for fi, (name, theta, kind, partners) in enumerate(TRF.build_fixtures()):
        static = 100 * TBS.ler(theta, static_w)
        right = 100 * TBS.ler(theta, rtl(TBS.llrs(theta)))
        wrong = max(100 * TBS.ler(theta, rtl(TBS.llrs(p))) for p in partners)
        thr, has_pen = (right + wrong) / 2, (wrong - right) >= 1.0
        wins = [TLB.draw_window(theta, TRC.W, np.random.default_rng([TRC.SEED_WINDOW, fi, r])) for r in range(REPEATS)]
        for rule, fn in rules.items():
            for n in N_LIST:
                v = []
                for r in range(REPEATS):
                    lab = TLB.draw_labeled(theta, n, np.random.default_rng([TRC.SEED_LABELS, fi, n, r]))
                    lab = flip(lab, Q, np.random.default_rng([6333, fi, n, r]))
                    v.append(100 * TBS.ler(theta, rtl(fn(lab, wins[r]))))
                v = np.array(v); kw = int((v > thr).sum()); lo, hi = TRC.wilson(kw, REPEATS)
                rows.append(dict(fixture=name, kind=kind, rule=rule, N=n, q=Q, repeats=REPEATS, has_penalty=has_pen,
                                 mean_ler=v.mean(), excess_over_static=v.mean() - static,
                                 wrong_k=kw, wilson_hi=hi))
                print(f"{name:28s} {rule:9s} N={n:4d} q={Q} ler={v.mean():6.2f} wrong={kw}/{REPEATS} [{lo:.2f},{hi:.2f}]")
    if RUN:
        ART.mkdir(exist_ok=True)
        with open(ART / "rule_comparison_noisy.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n=== q={Q} withheld: fixtures within 10% wrong-alias (Wilson upper bound), of those with a penalty ===")
    for rule in rules:
        for n in N_LIST:
            pr = [r for r in rows if r["rule"] == rule and r["N"] == n and r["has_penalty"]]
            print(f"  {rule:9s} N={n:4d}: {sum(r['wilson_hi'] <= 0.10 for r in pr)}/{len(pr)}")