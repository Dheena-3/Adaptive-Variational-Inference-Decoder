"""Full calibration-rule comparison (pre-registration: docs/calibration/RULE_COMPARISON_PREREG.md).
Opt-in:  AVID_RULES_FULL=1 [AVID_RULES_REPEATS=100] pytest tests/unit/test_rule_comparison_full.py -v -s"""
import csv, os, pathlib
import numpy as np
import pytest

try:
    import test_burst_sweeps as TBS
    import test_label_budget as TLB
    import test_heldout_aliases as THA
    import test_rule_comparison as TRC
    from test_burst_sweeps import rtl  # noqa: F401
except ImportError:
    from tests.unit import test_burst_sweeps as TBS
    from tests.unit import test_label_budget as TLB
    from tests.unit import test_heldout_aliases as THA
    from tests.unit import test_rule_comparison as TRC
    from tests.unit.test_burst_sweeps import rtl  # noqa: F401

RUN = os.environ.get("AVID_RULES_FULL") == "1"
REPEATS = int(os.environ.get("AVID_RULES_REPEATS", 100))
N_LIST = [0, 64, 128, 256, 512, 1024]
MIN_PENALTY, WRONG_MAX = 1.0, 0.10
ART = pathlib.Path(__file__).parent / "artifacts"


def build_fixtures():
    th = {n: t for n, t, _ in TRC.FIXTURES}
    fx = [
        ("Z4Z5 burst", th["Z4Z5 burst"], "pair", [th["Z3 burst"]]),
        ("Z3 burst", th["Z3 burst"], "single", [th["Z4Z5 burst"]]),
        ("sachin_correlated_noise", th["sachin_correlated_noise"], "pair", [th["sachin_alias_single_matched"]]),
        ("sachin_heldout_multi_pair", th["sachin_heldout_multi_pair"], "pair", [th["sachin_heldout_alias_single"]]),
        ("sachin_alias_single_matched", th["sachin_alias_single_matched"], "single", [th["sachin_correlated_noise"]]),
        ("sachin_heldout_alias_single", th["sachin_heldout_alias_single"], "single", [th["sachin_heldout_multi_pair"]]),
    ]
    for k, partners in THA.heldout_bursts().items():
        fx.append((f"heldout_{THA.NAMES[k]}", TLB.theta_burst(k), "single" if k < 9 else "pair",
                   [TLB.theta_burst(j) for j in partners]))
    return fx


@pytest.mark.skipif(not RUN, reason="slow; set AVID_RULES_FULL=1")
def test_rule_comparison_full(rtl):
    sd = [int(TBS.LOG[c]) for c in rtl(TBS.llrs(TBS.BASE))]
    rules = dict(TRC.RULES)
    rules["B_veto"] = TRC.make_rule_B(sd)
    static_w = rtl(TBS.llrs(TBS.BASE))
    rows = []
    for fi, (name, theta, kind, partners) in enumerate(build_fixtures()):
        J = TBS.joint(theta)
        floor = 100 * np.minimum(J[:, 0], J[:, 1]).sum()
        static = 100 * TBS.ler(theta, static_w)
        right = 100 * TBS.ler(theta, rtl(TBS.llrs(theta)))
        wrong = max(100 * TBS.ler(theta, rtl(TBS.llrs(p))) for p in partners)
        thr, has_pen = (right + wrong) / 2, (wrong - right) >= MIN_PENALTY
        windows = [TLB.draw_window(theta, TRC.W, np.random.default_rng([TRC.SEED_WINDOW, fi, r]))
                   for r in range(REPEATS)]
        for rule, fn in rules.items():
            for n in N_LIST:
                v = np.array([100 * TBS.ler(theta, rtl(fn(
                    TLB.draw_labeled(theta, n, np.random.default_rng([TRC.SEED_LABELS, fi, n, r])), windows[r])))
                    for r in range(REPEATS)])
                kw = int((v > thr).sum()); lo, hi = TRC.wilson(kw, REPEATS)
                worse = int((v > static + TRC.HARM_PP).sum())
                rows.append(dict(fixture=name, kind=kind, rule=rule, N=n, repeats=REPEATS, floor=floor,
                                 static=static, right=right, wrong_weights=wrong, has_penalty=has_pen,
                                 mean_ler=v.mean(), excess_over_floor=v.mean() - floor,
                                 excess_over_static=v.mean() - static, wrong_k=kw, wrong_frac=kw / REPEATS,
                                 wilson_lo=lo, wilson_hi=hi, worse_than_static=worse / REPEATS))
                print(f"{name:28s} {rule:9s} N={n:4d} ler={v.mean():6.2f} floor={floor:5.2f} "
                      f"wrong={kw}/{REPEATS} [{lo:.2f},{hi:.2f}] worse-than-static={worse}/{REPEATS}")
    ART.mkdir(exist_ok=True)
    with open(ART / "rule_comparison_full.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    pick = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    print(f"\n=== Wrong-alias at N=512 (k/n, Wilson 95%), {REPEATS} repeats; '-' = no alias penalty ===")
    for fx in dict.fromkeys(r["fixture"] for r in rows):
        cells = []
        for rule in rules:
            r = pick(fixture=fx, rule=rule, N=512)[0]
            cells.append(f"{rule} {r['wrong_k']}/{REPEATS} [{r['wilson_lo']:.2f},{r['wilson_hi']:.2f}]"
                         if r["has_penalty"] else f"{rule} -")
        print(f"  {fx:28s} " + " | ".join(cells))

    print("\n=== Smallest N with Wilson upper bound <= 10% ===")
    for rule in rules:
        for fx in dict.fromkeys(r["fixture"] for r in rows):
            ok = [r["N"] for r in pick(fixture=fx, rule=rule) if r["has_penalty"] and r["wilson_hi"] <= WRONG_MAX]
            print(f"  {rule:9s} {fx:28s} {min(ok) if ok else '>1024'}")

    print(f"\n=== Harm on singles (excess over static > {TRC.HARM_PP} pp => DISQUALIFIED) ===")
    dq = {}
    for rule in rules:
        for n in (256, 512):
            bad = [r["fixture"] for r in pick(rule=rule, N=n, kind="single") if r["excess_over_static"] > TRC.HARM_PP]
            print(f"  {rule:9s} N={n}: {'DISQUALIFIED on ' + str(bad) if bad else 'qualifies'}")
            if n == 512 and bad:
                dq[rule] = bad

    print("\n=== Pair fixtures fixed at N=512 (wrong fraction <= 10%) ===")
    for rule in rules:
        pr = [r for r in pick(rule=rule, N=512, kind="pair") if r["has_penalty"]]
        pt = sum(r["wrong_frac"] <= WRONG_MAX for r in pr); wl = sum(r["wilson_hi"] <= WRONG_MAX for r in pr)
        print(f"  {rule:9s} point estimate {pt}/{len(pr)}   Wilson upper bound {wl}/{len(pr)}"
              f"{'   (disqualified)' if rule in dq else ''}")
    assert min(r["excess_over_floor"] for r in rows) > -1e-6      # nothing beats the Bayes floor