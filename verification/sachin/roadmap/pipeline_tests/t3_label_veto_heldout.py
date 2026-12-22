"""T3  Labeled calibration on held-out aliases (gate G3, pre-registered rule).
Claim: 256 labeled calibration rounds cut the single-hot LER on held-out alias models, and do not harm held-out pairs.
Runs needed: scenarios {heldout_alias_single_08, heldout_multi_pair_12_67} x modes {joint_dp_proj, avid_r2d2} x labels {0, 256}
x N seeds (>= 50 recommended), 4096 rounds, window 256.  Calibration seeds must be CAL_SEED_OFFSET + evaluation seed (disjoint).
Rule (Bonferroni over the four comparisons, i.e. 98.75% percentile interval of the paired relative change, labels 256 vs 0):
  singles: upper bound < 0          pairs: upper bound < +2%"""
from common import (
    CAL_SEED_OFFSET,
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

SINGLE, PAIR = "heldout_alias_single_08", "heldout_multi_pair_12_67"
MODES = ("joint_dp_proj", "avid_r2d2")


def jobs(a):
    return [dict(test="T3", scenario=sc, mode=m, seed=s, rounds=4096, window=256, commit_delay=0, labels=L,
                 calibration_seed=CAL_SEED_OFFSET + s if L else None, trace=False)
            for sc in (SINGLE, PAIR) for m in MODES for L in (0, 256) for s in range(a.seed_base, a.seed_base + a.n_seeds)]


def check(rows, a):
    v = Verdict("T3", "label veto on held-out aliases (G3)")
    rows = [r for r in rows if r.get("test") == "T3"]
    if not require_fields(rows, ["scenario", "mode", "seed", "labels", "avid_failures", "static_failures", "decoded_rounds", "scoring_source", "backend", "pipeline_commit"], v, "schema"):
        return v
    bad = sorted({r["scoring_source"] for r in rows} - set(GOOD_SCORING))
    v.add("C1 truth scoring", "FAIL" if bad else "PASS", f"scoring sources {sorted({r['scoring_source'] for r in rows})}")
    leaks = [r for r in rows if r["labels"] and r.get("calibration_seed") is not None and r["calibration_seed"] == r["seed"]]
    seeds_ok = all(r.get("calibration_seed") is not None for r in rows if r["labels"])
    v.add("C2 calibration seeds disjoint", "FAIL" if leaks else ("PASS" if seeds_ok else "INCONCLUSIVE"),
          "calibration_seed equals an evaluation seed" if leaks else ("recorded and different from every evaluation seed" if seeds_ok else "calibration_seed not recorded"))
    for sc in (SINGLE, PAIR):
        st = sel(rows, scenario=sc, mode=MODES[0], labels=0)
        if len(st) >= 20:
            ok, p, z = within_se(st, "static_failures", em.reference(sc)["static"])
            v.add(f"C3 static LER {sc}", "PASS" if ok else "FAIL", f"measured {100*p:.3f}% vs exact {100*em.reference(sc)['static']:.3f}% (z = {z:+.1f}, limit 4)")
    for sc in (SINGLE, PAIR):
        for m in MODES:
            off = by_seed(sel(rows, scenario=sc, mode=m, labels=0), "avid_failures"); on = by_seed(sel(rows, scenario=sc, mode=m, labels=256), "avid_failures")
            pt, draws, n = paired_rel_change(off, on)
            if draws is None: v.add(f"C4 {sc} {m}", "INCONCLUSIVE", f"only {n} paired seeds (need >= 5, 50 recommended)"); continue
            lo, hi = ci(draws, 1 - 0.05 / 4)
            if sc == SINGLE: ok, rule = hi < 0, "upper < 0"
            else: ok, rule = hi < 2, "upper < +2%"
            v.add(f"C4 {sc} {m}", "PASS" if ok else "FAIL", f"{pt:+.1f}% [{lo:+.1f}, {hi:+.1f}] (98.75% interval), rule {rule}, n = {n}")
    return v


if __name__ == "__main__":
    raise SystemExit(make_cli("t3", jobs, check))
