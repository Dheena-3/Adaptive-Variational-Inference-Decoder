"""Positive and negative controls: every test must PASS on a healthy synthetic pipeline and FAIL on a pipeline with the defect it targets.
The synthetic pipelines draw failure counts from the exact model (binomial), so no daemon is involved.   python selftest.py"""
import math, sys
import numpy as np
import exact_model as em
import t1_matched_alias_trap as T1, t2_commit_delay_edge as T2, t3_label_veto_heldout as T3, t4_truth_scoring as T4, t5_commit_invariants_rtl as T5
from types import SimpleNamespace as NS

rng = np.random.default_rng(123); N = 40
fails = []


def rec(job, avid, static, **kw):
    r = dict(test=job["test"], scenario=job["scenario"], mode=job["mode"], seed=job["seed"], rounds=job["rounds"], window=job["window"],
             commit_delay=job.get("commit_delay", 0), labels=job.get("labels", 0), decoded_rounds=job["rounds"], avid_failures=int(avid),
             static_failures=int(static), scoring_source="generator_truth", backend="python_model", pipeline_commit="selftest")
    r.update(kw); return r


def binom(n, p): return rng.binomial(n, p)


def expect(name, verdict, want):
    got = verdict.overall(); ok = got == want
    print(f"{'ok ' if ok else 'BAD'} {name}: {got} (wanted {want})")
    if not ok: fails.append(name); print(verdict.report())


a = NS(seed_base=1, n_seeds=N, expect="fixed", stim_dir="/tmp/selftest_stim")

# ---------------- T1
def t1(adapt, scoring="generator_truth"):
    rows = []
    for j in T1.jobs(a):
        ref = em.reference(j["scenario"]); n = j["rounds"]
        st = binom(n, ref["static"]); ad = st if (j["mode"] == "static" or not adapt) else binom(n, ref["pair_rule"])
        rows.append(rec(j, ad, st, scoring_source=scoring))
    return rows
expect("T1 healthy pipeline", T1.check(t1(True), a), "PASS")
expect("T1 no adaptation at all", T1.check(t1(False), a), "FAIL")
expect("T1 scored against static output", T1.check(t1(True, "static_output"), a), "FAIL")

# ---------------- T2
def t2(kind):
    rows = []
    for j in T2.jobs(a):
        W, D = j["window"], j["commit_delay"]; epochs = j["rounds"] // W
        if kind == "fixed": commits = epochs - math.ceil(D / W) + int(rng.integers(0, 2))
        else: commits = epochs if D <= W else 1
        st = binom(j["rounds"], 0.09); ad = st if commits <= 1 else binom(j["rounds"], 0.06)
        rows.append(rec(j, ad, st, weight_bank_commits=commits))
    return rows
a2 = NS(**{**vars(a), "expect": "fixed"}); a2s = NS(**{**vars(a), "expect": "stock"})
expect("T2 repaired scheduler vs --expect fixed", T2.check(t2("fixed"), a2), "PASS")
expect("T2 stock scheduler vs --expect fixed", T2.check(t2("stock"), a2), "FAIL")
expect("T2 stock scheduler vs --expect stock", T2.check(t2("stock"), a2s), "PASS")
expect("T2 repaired scheduler vs --expect stock", T2.check(t2("fixed"), a2s), "FAIL")

# ---------------- T3
def t3(effect_single, effect_pair, leak=False):
    rows = []
    for j in T3.jobs(a):
        ref = em.reference(j["scenario"]); base = ref["pair_rule"] if j["mode"] == "avid_r2d2" else ref["pair_rule"]
        eff = effect_single if j["scenario"] == T3.SINGLE else effect_pair
        p = base * (1 + eff) if j["labels"] else base
        st = binom(j["rounds"], ref["static"]); ad = binom(j["rounds"], min(p, 0.9))
        r = rec(j, ad, st)
        if j["labels"]: r["calibration_seed"] = j["seed"] if leak else j["calibration_seed"]
        rows.append(r)
    return rows
expect("T3 labels help singles, harmless to pairs", T3.check(t3(-0.6, -0.05), a), "PASS")
expect("T3 labels have no effect", T3.check(t3(0.0, 0.0), a), "FAIL")
expect("T3 labels harm pairs", T3.check(t3(-0.6, +0.10), a), "FAIL")
expect("T3 calibration seed equals evaluation seed", T3.check(t3(-0.6, -0.05, leak=True), a), "FAIL")

# ---------------- T4
def t4(sidecar_ok, refuse):
    rows = []
    a4 = NS(**{**vars(a), "stim_dir": "/tmp/selftest_stim"})
    for j in T4.jobs(a4):
        ref = em.reference(j["scenario"]); n = j["rounds"]; kind = j["kind"]
        st = binom(n, ref["static"]); ad = binom(n, ref["pair_rule"]) if j["mode"] != "static" else st
        if kind == "sidecar": r = rec(j, ad, st, scoring_source="sidecar" if sidecar_ok else "static_output")
        elif refuse: r = rec(j, 0, 0, scoring_source="none", decoded_rounds=0)
        else: r = rec(j, 0, 0, scoring_source="static_output" if kind == "zeros" else "seqno_bits")
        r["kind"] = kind; r["stimulus_sha256"] = j["stimulus_sha256"]; rows.append(r)
    return rows
expect("T4 sidecar scored, unscorable files refused", T4.check(t4(True, True), a), "PASS")
expect("T4 unscorable files reported as results", T4.check(t4(True, False), a), "FAIL")
expect("T4 sidecar ignored", T4.check(t4(False, True), a), "FAIL")

# ---------------- T5
def t5(dead_flag, rtl_differs=False, break_chain=False):
    rows = []
    for j in T5.jobs(a):
        W, D = j["window"], j["commit_delay"]; epochs = j["rounds"] // W; commits = 1 if D >= 1500 else epochs - math.ceil(D / W)
        for backend in ("verilator_rtl", "cpp_mirror"):
            hw = 1; tr = []; cs = 1000
            for ep in range(epochs):
                land = ep > math.ceil(D / W) and commits > 1
                if land: hw += 1
                before = cs; cs = cs + 1 if land else cs
                tr.append(dict(epoch=ep, commit_requested=True, commit_acked=False, hw_epoch=hw, checksum_before=before, checksum_after=cs))
                if break_chain and ep == 5: cs += 7      # weights change between epochs with no epoch advance
            st = 1000; ad = 900 + (3 if (rtl_differs and backend == "verilator_rtl") else 0)
            rows.append(rec(j, ad, st, backend=backend, weight_bank_commits=hw, trace=tr, health_flag=(dead_flag if commits <= 1 else False), bp_core_cycles_mean=17.0))
    return rows
expect("T5 healthy (dead scheduler flagged)", T5.check(t5(True), a), "PASS")
expect("T5 dead scheduler silent", T5.check(t5(False), a), "FAIL")
expect("T5 RTL differs from reference", T5.check(t5(True, rtl_differs=True), a), "FAIL")
expect("T5 unaccounted weight change", T5.check(t5(True, break_chain=True), a), "FAIL")

print("\nself-test:", "ALL AS EXPECTED" if not fails else f"{len(fails)} UNEXPECTED: {fails}")
sys.exit(1 if fails else 0)
