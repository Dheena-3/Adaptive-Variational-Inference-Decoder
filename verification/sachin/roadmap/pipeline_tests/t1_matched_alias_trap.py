"""T1  Matched alias trap (pre-registered rules in PREREGISTRATION_PIPELINE.md).
Claim under test: when a single-qubit fault produces exactly the same 16-bin syndrome histogram as a correlated pair,
adaptive controllers that use the pair rule gain on the pair and lose on the single, and the static decoder's LER
equals the exact value.  The test PASSES when the pipeline reproduces the independent model's prediction.
Runs needed: 2 scenarios x modes {static, joint_dp_proj, avid_r2d2} x N seeds, 4096 rounds, window 256, delay 0."""
import numpy as np
from common import (
    GOOD_SCORING,
    Verdict,
    by_seed,
    ci,
    make_cli,
    paired_rel_change,
    require_fields,
    sel,
    within_se,
)
import exact_model as em

PAIR, SINGLE = "correlated_noise", "alias_single_hot_matched"
ADAPTIVE = ("joint_dp_proj", "avid_r2d2")


def jobs(a):
    return [dict(test="T1", scenario=sc, mode=m, seed=s, rounds=4096, window=256, commit_delay=0, labels=0, trace=False)
            for sc in (PAIR, SINGLE) for m in ("static",) + ADAPTIVE for s in range(a.seed_base, a.seed_base + a.n_seeds)]


def check(rows, a):
    v = Verdict("T1", "matched alias trap")
    rows = [r for r in rows if r.get("test") == "T1"]
    if not require_fields(rows, ["scenario", "mode", "seed", "decoded_rounds", "avid_failures", "static_failures", "scoring_source", "backend", "pipeline_commit"], v, "schema"):
        return v
    # C1 the two scenarios really have the same histogram (exact model, independent of the pipeline)
    d = np.abs(em.reference(PAIR)["p_syndrome"] - em.reference(SINGLE)["p_syndrome"]).max()
    v.add("C1 same histogram", "PASS" if d < 1e-9 else "FAIL", f"exact model: max |dP(s)| = {d:.1e} (limit 1e-9)")
    # C2 scoring is against the true error
    bad = sorted({r["scoring_source"] for r in rows} - set(GOOD_SCORING))
    v.add("C2 truth scoring", "FAIL" if bad else "PASS", f"scoring sources {sorted({r['scoring_source'] for r in rows})}" + (f"; not acceptable: {bad}" if bad else ""))
    for sc in (PAIR, SINGLE):
        st = sel(rows, scenario=sc, mode="static")
        if len(st) < 20: v.add(f"C3 static LER {sc}", "INCONCLUSIVE", f"{len(st)} static runs, need >= 20"); continue
        ok, p, z = within_se(st, "static_failures", em.reference(sc)["static"])
        v.add(f"C3 static LER {sc}", "PASS" if ok else "FAIL", f"measured {100*p:.3f}% vs exact {100*em.reference(sc)['static']:.3f}% (z = {z:+.1f}, limit 4)")
    # C4 pair gain, C5 single harm, paired by seed against the static run of the same seed
    for sc, label, test in ((PAIR, "C4 pair gain", lambda lo, hi: hi < -30), (SINGLE, "C5 single harm", lambda lo, hi: lo > 100)):
        base = by_seed(sel(rows, scenario=sc, mode="static"), "avid_failures")
        for m in ADAPTIVE:
            pt, draws, n = paired_rel_change(base, by_seed(sel(rows, scenario=sc, mode=m), "avid_failures"))
            if draws is None: v.add(f"{label} {m}", "INCONCLUSIVE", f"only {n} paired seeds"); continue
            lo, hi = ci(draws)
            rule = "upper CI < -30%" if sc == PAIR else "lower CI > +100%"
            v.add(f"{label} {m}", "PASS" if test(lo, hi) else "FAIL", f"{pt:+.1f}% [{lo:+.1f}, {hi:+.1f}], rule: {rule}, n = {n}")
    return v


if __name__ == "__main__":
    raise SystemExit(make_cli("t1", jobs, check))
