"""Analysis for Sachin's roadmap-closure runs. All tables come from raw JSONL; nothing typed by hand.
Usage: python3 -I analyze_roadmap.py RESULTS_DIR AVID_MODEL_DIR > tables.md ; also writes RESULTS_DIR/summary.json"""
import json, sys, collections, math, numpy as np
R = sys.argv[1]; sys.path.insert(0, sys.argv[2])
from avid_model import dp_joint, map_decision, ler_of
def load(name):
    rows, fails = [], []
    import gzip, os
    path = f"{R}/{name}.jsonl" if os.path.exists(f"{R}/{name}.jsonl") else f"{R}/{name}.jsonl.gz"
    try:
        for l in (gzip.open(path, "rt") if path.endswith(".gz") else open(path)):
            d = json.loads(l); (fails if d.get("failed") else rows).append(d)
    except FileNotFoundError: pass
    return rows, fails
def ler(r): return r["raw_avid_z_failures"] / max(1, r["decoded_rtl_transactions"])
def sler(r): return r["raw_static_b0_failures"] / max(1, r["decoded_rtl_transactions"])
rng = np.random.default_rng(0)
def rel_ci(a, b, B=5000):
    a, b = np.asarray(a, float), np.asarray(b, float); n = len(a)
    idx = rng.integers(0, n, (B, n)); v = 100 * (b[idx].mean(1) / a[idx].mean(1) - 1)
    return 100 * (b.mean() / a.mean() - 1), np.percentile(v, 2.5), np.percentile(v, 97.5), v
def boot_p(v):  # two-sided bootstrap p-value for H0: change = 0
    return min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()) + 1 / len(v))
fmt = lambda c: f"{c[0]:+.1f}% [{c[1]:+.1f}, {c[2]:+.1f}]"
summary = {}; out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))

# ---------- R4 exact Bayes oracle ----------
def theta(sc):
    t = np.full(21, 0.004); t[:9] = 0.012
    m = lambda ps, pp, pb: 0.5 * (1 - (1 - 2 * ps) * (1 - 2 * pp) / (1 - 2 * pb))
    if sc == "correlated_noise": t[4] = .055; t[12] = .075
    elif sc == "alias_single_hot": t[4] = .055; t[3] = .075
    elif sc == "alias_single_hot_matched": t[4] = .055; t[3] = m(.012, .075, .004)
    elif sc == "heldout_multi_pair_12_67": t[1] = t[2] = .042; t[6] = t[7] = .045; t[10] = .078; t[13] = .082
    elif sc == "heldout_alias_single_08": t[1] = t[2] = .042; t[6] = t[7] = .045; t[0] = m(.012, .078, .004); t[8] = m(.012, .082, .004)
    else: return None
    return t
oracle = {}
for sc in ["correlated_noise", "alias_single_hot", "alias_single_hot_matched", "heldout_multi_pair_12_67", "heldout_alias_single_08"]:
    Pj = dp_joint(theta(sc)); oracle[sc] = 100 * ler_of(Pj, map_decision(Pj))
summary["R4_oracle_ler_pct"] = oracle

# ---------- R1 ----------
r1, f1 = load("r1"); summary["R1_runs"] = len(r1); summary["R1_failed"] = len(f1)
if r1:
    P("## R1: all controller modes vs static (mean LER %, change vs static with 95% paired bootstrap CI, seeds better than static)\n")
    by = collections.defaultdict(dict)
    for r in r1: by[(r["scenario"], r["mode"])][r["seed"]] = r
    scs = sorted({k[0] for k in by}); modes = ["static", "tuned_static", "marginal_lbfgs", "joint_dp_proj", "heuristic", "b2_pid", "b3_covariance", "b4_oracle", "avid_r2d2"]
    summary["R1"] = {}
    for sc in scs:
        st = by[(sc, "static")]; seeds = sorted(st)
        P(f"### {sc} (n={len(seeds)} seeds" + (f", exact Bayes-optimal LER {oracle[sc]:.2f}%)" if sc in oracle else ")"))
        P("| mode | mean LER % | vs static | better seeds |"); P("|---|---|---|---|")
        a = [ler(st[s]) for s in seeds]
        for m in modes:
            if (sc, m) not in by: continue
            d = by[(sc, m)]; ss = [s for s in seeds if s in d]; b = [ler(d[s]) for s in ss]
            if m == "static": P(f"| static | {100*np.mean(a):.2f} | baseline | - |"); summary["R1"][f"{sc}|static"] = dict(ler=100*np.mean(a)); continue
            c = rel_ci([ler(st[s]) for s in ss], b); better = sum(ler(d[s]) < ler(st[s]) for s in ss)
            P(f"| {m} | {100*np.mean(b):.2f} | {fmt(c)} | {better}/{len(ss)} |")
            summary["R1"][f"{sc}|{m}"] = dict(ler=100*np.mean(b), rel=c[0], lo=c[1], hi=c[2], better=better, n=len(ss))
        P("")
    jd = [(r["raw_avid_z_failures"]) for r in r1 if r["mode"] == "joint_dp_proj"]; hd = [(r["raw_avid_z_failures"]) for r in r1 if r["mode"] == "heuristic"]
    same = all(by[(k[0], "joint_dp_proj")][s]["raw_avid_z_failures"] == by[(k[0], "heuristic")][s]["raw_avid_z_failures"] for k in by if k[1] == "heuristic" for s in by[k])
    P(f"Determinism check: heuristic (same code path as joint_dp_proj) identical per run: {same}\n"); summary["R1_heuristic_identical"] = same
    stat_same = all(len({by[(sc, m)][s]["raw_static_b0_failures"] for m in modes if (sc, m) in by and s in by[(sc, m)]}) == 1 for sc in scs for s in by[(sc, "static")])
    P(f"Matched-trajectory check: static failure count identical across all 9 modes for every scenario/seed: {stat_same}\n"); summary["R1_static_identical_across_modes"] = stat_same

# ---------- R2 ----------
r2, f2 = load("r2"); summary["R2_runs"] = len(r2); summary["R2_failed"] = len(f2)
if r2:
    P("## R2: labeled-calibration budget sweep (change vs labels off, same mode, paired by seed)\n")
    by = collections.defaultdict(dict)
    for r in r2: by[(r["scenario"], r["mode"], r["tag"])][r["seed"]] = r
    arms = ["R2_L64", "R2_L128", "R2_L256", "R2_L512", "R2_L1024", "R2_unlab256"]
    summary["R2"] = {}; prim = []
    for sc in ["correlated_noise", "alias_single_hot_matched", "heldout_multi_pair_12_67", "heldout_alias_single_08", "heldout_phenomenological_readout", "heldout_spatial_3qubit_streak"]:
        for m in ["joint_dp_proj", "avid_r2d2"]:
            base = by.get((sc, m, "R2_L0"));
            if not base: continue
            seeds = sorted(base); a = [ler(base[s]) for s in seeds]; st = [sler(base[s]) for s in seeds]
            P(f"### {sc}, {m} (n={len(seeds)}; static {100*np.mean(st):.2f}%, labels off {100*np.mean(a):.2f}%" + (f", Bayes-optimal {oracle[sc]:.2f}%)" if sc in oracle else ")"))
            P("| arm | mean LER % | vs labels off | vs static | veto at hot syndrome (share of seeds) |"); P("|---|---|---|---|---|")
            hot = {"correlated_noise": 4, "alias_single_hot_matched": 4, "heldout_multi_pair_12_67": 1, "heldout_alias_single_08": 1, "heldout_phenomenological_readout": 4, "heldout_spatial_3qubit_streak": 4}[sc]
            for arm in arms:
                d = by.get((sc, m, arm));
                if not d: continue
                ss = [s for s in seeds if s in d]
                if len(ss) < 2: continue
                a_ = [ler(base[s]) for s in ss]; st_ = [sler(base[s]) for s in ss]
                b = [ler(d[s]) for s in ss]; c = rel_ci(a_, b); cs = rel_ci(st_, b)
                vshare = np.mean([(d[s]["calibration"].get("label_veto_mask", 0) >> hot) & 1 for s in ss]) if arm != "R2_unlab256" else float("nan")
                P(f"| {arm[3:]} | {100*np.mean(b):.2f} | {fmt(c)} | {fmt(cs)} | {'' if math.isnan(vshare) else f'{vshare:.2f}'} |")
                summary["R2"][f"{sc}|{m}|{arm}"] = dict(n=len(ss), ler=100*np.mean(b), rel=c[0], lo=c[1], hi=c[2], rel_static=cs[0], veto_share=None if math.isnan(vshare) else vshare,
                                                        label_us=float(np.mean([d[s]["calibration"].get("label_elapsed_us", 0) for s in ss])))
                if arm == "R2_L256" and sc in ("heldout_alias_single_08", "heldout_multi_pair_12_67"): prim.append((sc, m, c))
            P("")
    # G3 primary with Holm
    P("### G3 primary comparisons (labeled 256 vs labels off), Holm-adjusted\n")
    ps = sorted([(boot_p(c[3]), sc, m, c) for sc, m, c in prim]); k = len(ps); g3 = {}
    P("| scenario | mode | change | bootstrap p | Holm p | rule | met |"); P("|---|---|---|---|---|---|---|")
    run_max = 0
    for i, (p, sc, m, c) in enumerate(ps):
        hp = min(1.0, max(run_max, (k - i) * p)); run_max = hp
        if sc == "heldout_alias_single_08":
            alpha = 0.05 / (k - i); lo, hi = np.percentile(c[3], [100 * alpha / 2, 100 * (1 - alpha / 2)])
            met = hi < 0; rule = f"Holm-adjusted CI upper < 0 (adj. CI [{lo:+.1f}, {hi:+.1f}])"
        else:
            met = c[2] < 2.0; rule = "CI upper < +2%"
        g3[f"{sc}|{m}"] = dict(rel=c[0], lo=c[1], hi=c[2], p=p, holm_p=hp, met=bool(met))
        P(f"| {sc} | {m} | {fmt(c)} | {p:.4f} | {hp:.4f} | {rule} | {'yes' if met else 'NO'} |")
    summary["G3"] = g3; summary["G3_pass"] = bool(g3) and all(v["met"] for v in g3.values())
    P(f"\nG3 overall (pre-registered rule): {'PASS' if summary['G3_pass'] else 'NOT MET, claim restricted'}\n")

# ---------- R3 ----------
r3, f3 = load("r3"); summary["R3_runs"] = len(r3); summary["R3_failed"] = len(f3)
if r3:
    P("## R3: burst length x commit delay (burst-window LER change vs static, paired by seed; post-burst excess failures per 1000 rounds)\n")
    P("Timebase assumption: 1 round = 1 us, so burst lengths 60/600/5000/20000/50000 rounds = 0.06/0.6/5/20/50 ms.\n")
    by = collections.defaultdict(dict)
    for r in r3: by[(r["tag"], r["window"], r["mode"])][r["seed"]] = r
    summary["R3"] = {}
    for W in (256, 1024):
        P(f"### window {W}"); P("| burst rounds | delay | mode | burst-window LER static % | mode % | change in burst | post-burst excess /1000 rounds | tracked? |"); P("|---|---|---|---|---|---|---|---|")
        for N in (60, 600, 5000, 20000, 50000):
            st = by.get((f"R3_N{N}_d0", W, "static"))
            if not st: continue
            seeds = sorted(st)
            for dly in (0, 256, 1500, 5000):
                for m in ("joint_dp_proj", "avid_r2d2"):
                    d = by.get((f"R3_N{N}_d{dly}", W, m))
                    if not d: continue
                    a = [st[s]["burst_window_static_ler"] for s in seeds]; b = [d[s]["burst_window_avid_ler"] for s in seeds]
                    c = rel_ci(a, b) if np.mean(a) > 0 else (float("nan"),) * 3
                    end = 2048 + N
                    def post_excess(r):
                        tr = [e for e in r.get("trace", []) if e["rounds"] is not None]
                        pre = [e for e in tr if e["rounds"] <= end]; last = tr[-1] if tr else None
                        if not pre or not last: return float("nan")
                        e0 = pre[-1]; dr = last["rounds"] - e0["rounds"]
                        return 1000 * ((last["cum_avid_fail"] - e0["cum_avid_fail"]) - (last["cum_static_fail"] - e0["cum_static_fail"])) / max(1, dr)
                    pe = np.nanmean([post_excess(d[s]) for s in seeds])
                    tracked = (not math.isnan(c[0])) and c[2] < 0
                    P(f"| {N} | {dly} | {m} | {100*np.mean(a):.2f} | {100*np.mean(b):.2f} | {fmt(c) if not math.isnan(c[0]) else 'n/a'} | {pe:+.2f} | {'yes' if tracked else 'no'} |")
                    summary["R3"][f"W{W}|N{N}|d{dly}|{m}"] = dict(static=100*np.mean(a), mode=100*np.mean(b), rel=c[0], lo=c[1], hi=c[2], post_excess_per_1000=pe, tracked=bool(tracked))
        P("")

# ---------- R3F: FIFO scheduler (post-hoc deviation) ----------
r3f, f3f = load("r3f"); summary["R3F_runs"] = len(r3f); summary["R3F_failed"] = len(f3f)
if r3f and r3:
    P("## R3F (post-hoc, not pre-registered): same burst cells with --scheduler-fifo, so commits with delay > window can land\n")
    P("Stock scheduler result for delay 1500/5000: only the boot commit lands (weight_bank_commits = 1), adaptive = static exactly. FIFO lets each bank land at its own window end + delay.\n")
    st_by = collections.defaultdict(dict)
    for r in r3:
        if r["mode"] == "static": st_by[(r["tag"].split("_d")[0], r["window"])][r["seed"]] = r
    fb = collections.defaultdict(dict)
    for r in r3f: fb[(r["tag"], r["window"], r["mode"])][r["seed"]] = r
    summary["R3F"] = {}
    for W in (256, 1024):
        P(f"### window {W}"); P("| burst rounds | delay | mode | static % | mode % | change in burst | commits (mean) | tracked? |"); P("|---|---|---|---|---|---|---|---|")
        for N in (60, 600, 5000, 20000, 50000):
            st = st_by.get((f"R3_N{N}", W))
            if not st: continue
            for dly in (256, 1500, 5000):
                for m in ("joint_dp_proj", "avid_r2d2"):
                    d = fb.get((f"R3F_N{N}_d{dly}", W, m))
                    if not d: continue
                    seeds = sorted(set(st) & set(d))
                    a = [st[s]["burst_window_static_ler"] for s in seeds]; b = [d[s]["burst_window_avid_ler"] for s in seeds]
                    c = rel_ci(a, b); tracked = c[2] < 0; cm = np.mean([d[s]["weight_bank_commits"] for s in seeds])
                    P(f"| {N} | {dly} | {m} | {100*np.mean(a):.2f} | {100*np.mean(b):.2f} | {fmt(c)} | {cm:.0f} | {'yes' if tracked else 'no'} |")
                    summary["R3F"][f"W{W}|N{N}|d{dly}|{m}"] = dict(static=100*np.mean(a), mode=100*np.mean(b), rel=c[0], lo=c[1], hi=c[2], commits=cm, tracked=bool(tracked))
        P("")
P(f"Run counts: R1 {summary['R1_runs']} ok / {summary['R1_failed']} failed; R2 {summary['R2_runs']} ok / {summary['R2_failed']} failed; R3 {summary['R3_runs']} ok / {summary['R3_failed']} failed; R3F {summary.get('R3F_runs',0)} ok / {summary.get('R3F_failed',0)} failed.")
print("\n".join(out))
json.dump(summary, open(f"{R}/summary.json", "w"), indent=1, default=float)
