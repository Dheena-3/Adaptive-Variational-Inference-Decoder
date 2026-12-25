#!/usr/bin/env python3
"""Task 2 helpers.   compare <base.metrics.json> <patched.metrics.json>   -> proves the patch changed no result
                    report  <dir> <scenario> <controller>  [--out file]   -> calibration-to-correction trace log"""
import json, re, sys
from pathlib import Path

TIMING = re.compile(r"(elapsed|utilization|_us\b|_ms\b|_ns\b|time|latency|wall|duration|timestamp|date)", re.I)
def flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, f"{pre}{k}.")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from flat(v, f"{pre}{i}.")
    else: yield pre[:-1], o
def jl(p): return [json.loads(l) for l in open(p) if l.strip()]
def par(m, qs): return sum((m >> q) & 1 for q in qs) & 1

def compare(a, b):
    A, B = dict(flat(json.load(open(a)))), dict(flat(json.load(open(b))))
    diff = [k for k in sorted(set(A) | set(B)) if A.get(k) != B.get(k)]
    real = [k for k in diff if not TIMING.search(k)]
    print(f"{len(A)} keys; differing: {len(diff)} (timing-like, ignored: {len(diff) - len(real)}; other: {len(real)})")
    for k in real[:20]: print(f"  DIFF {k}: {A.get(k)} -> {B.get(k)}")
    for k in diff:
        if k not in real: print(f"  (timing-like, ignored) {k}: {A.get(k)} -> {B.get(k)}")
    print("RESULT:", "IDENTICAL (patch is logging-only)" if not real else "DIFFERENT")
    return 1 if real else 0

def report(d, sc, ctl, out=None):
    d = Path(d); pre = d / f"{sc}_{ctl}"; L = []
    P = lambda s="": L.append(s)
    cal = json.load(open(f"{pre}.trace.jsonl.calib.json")); W = jl(f"{pre}.trace.jsonl.weights.jsonl")
    R = jl(f"{pre}.trace.jsonl.rounds.jsonl"); T = jl(f"{pre}.trace.jsonl"); ok = True
    P(f"CALIBRATION-TO-CORRECTION TRACE   scenario={sc}  controller={ctl}  seed={cal['seed']}")
    P("Path: daemon-internal record lab_sl[16][2] (NOT the Python CalibrationRecord).  Calibration-mode=off => trace field calibration_id='cal_none' is expected;")
    P("      the labelled path is controlled by --calibration-labels/--calibration-rule.")
    P("\n== 1. LABELLED COUNTS n(s,l) ==")
    C = cal["counts_sl"]; n = sum(a + b for a, b in C)
    chk = n == cal["counts_sl_sum"] == cal["labels_requested"]
    ok &= chk; P(f"[{'PASS' if chk else 'FAIL'}] counts sum to labels requested: {n} vs {cal['labels_requested']}")
    P("  s   n(l=0) n(l=1)  P(l=1|s)  majority"); maj = {}
    for s, (a, b) in enumerate(C):
        if a + b: maj[s] = int(b > a); P(f"  {s:#04x} {a:6d} {b:6d}   {b/(a+b):6.3f}    {maj[s]}")
    P("\n== 2. SELECTED RULE ==")
    P(f"  rule={cal['rule']}  use_hybrid_fit={cal['use_hybrid_fit']}  label_flip={cal['label_flip']}  calibration_seed={cal['calibration_seed']}")
    P(f"  veto mask raw={cal['lab_veto_raw']:#06x} effective in estimator={cal['pair_rule_veto_mask_effective']:#06x}")
    P("\n== 3. ESTIMATOR WEIGHTS -> RTL WEIGHT UPDATE (per epoch; Q7.8 = raw/256) ==")
    P("  epoch hw_epoch acked cycles  q78_z[0..8]")
    for w in W[:6]: P(f"  {w['epoch']:5d} {w['hw_epoch']:8d} {str(w['commit_acked']):5} {w['commit_cycles']:6d}  {w['q78_z']}")
    if len(W) > 6: P(f"  ... {len(W)} epochs in total")
    acked = sum(w["commit_acked"] for w in W)
    chain = all(T[i]["checksum_after"] == T[i + 1]["checksum_before"] for i in range(len(T) - 1))
    changed = all((T[i]["checksum_after"] != T[i]["checksum_before"]) == (W[i]["q78_z"] != W[i - 1]["q78_z"] or W[i]["q78_x"] != W[i - 1]["q78_x"])
                  for i in range(1, min(len(T), len(W))) if W[i]["commit_acked"])
    P(f"[{'PASS' if len(W) == len(T) else 'FAIL'}] weights log and trace have the same epoch count: {len(W)} vs {len(T)}")
    P(f"[{'PASS' if chain else 'FAIL'}] checksum_after(epoch k) == checksum_before(epoch k+1)")
    P(f"[{'PASS' if changed else 'WARN'}] on acknowledged commits, checksum changes exactly when the Q7.8 weights change")
    P(f"  commits acknowledged: {acked}/{len(W)}; commit cycles seen: {sorted({w['commit_cycles'] for w in W})}")
    ok &= len(W) == len(T) and chain
    P("\n== 4. FINAL CORRECTION (RTL output) vs LABELLED MAJORITY ==")
    P("  per syndrome: class of the RTL's Z correction = parity of cz on qubits {0,3,6}")
    P("  s   rounds  RTL class1 frac  static class1 frac  label majority")
    for s in sorted(maj):
        rs = [r for r in R if r["sx"] == s]
        if len(rs) >= 20:
            P(f"  {s:#04x} {len(rs):6d}   {sum(par(r['cz'],[0,3,6]) for r in rs)/len(rs):8.3f}        {sum(par(r['static_cz'],[0,3,6]) for r in rs)/len(rs):8.3f}            {maj[s]}")
    P("  first rounds at syndrome 0x4 (Z3 single vs Z4Z5 pair alias):")
    for r in [r for r in R if r["sx"] == 4][:5]:
        P(f"    round {r['round']}: true err_z={r['err_z']:09b} RTL cz={r['cz']:09b} static={r['static_cz']:09b} z_fail={r['z_fail']} hw_epoch={r['hw_epoch']}")
    P("\n  decision at 0x4 by hardware weight epoch (hw_epoch 1 = boot weights, >=2 = after a labelled-fit commit):")
    P("  hw_epoch  rounds@0x4  RTL class1 frac  z_fail")
    by = {}
    for r in R:
        if r["sx"] == 4: by.setdefault(r["hw_epoch"], []).append(r)
    for h in sorted(by):
        rs = by[h]; P(f"  {h:8d} {len(rs):10d}   {sum(par(r['cz'],[0,3,6]) for r in rs)/len(rs):10.3f}      {sum(r['z_fail'] for r in rs)}")
    tr = [r for r in R if r["truth"]]
    P(f"\n  rounds logged {len(R)}; with truth {len(tr)}; RTL z_fail rate {sum(r['z_fail'] for r in tr)/max(1,len(tr)):.4%}; "
      f"static-decoder fail rate {sum(par(r['static_cz'] ^ r['err_z'], [0,3,6]) and 1 or 0 for r in tr)/max(1,len(tr)):.4%} (parity-set test, informational)")
    P(f"  last trace line: cum_static_fail={T[-1]['cum_static_fail']} cum_avid_fail={T[-1]['cum_avid_fail']} rounds={T[-1]['rounds']}")
    zf = sum(r["z_fail"] for r in tr); sf = sum(par(r["static_cz"] ^ r["err_z"], [0, 3, 6]) for r in tr)
    P(f"[{'PASS' if zf == T[-1]['cum_avid_fail'] else 'WARN'}] rounds-log RTL failures ({zf}) == trace cum_avid_fail ({T[-1]['cum_avid_fail']})")
    P(f"[{'PASS' if sf == T[-1]['cum_static_fail'] else 'WARN'}] rounds-log static failures by parity test ({sf}) == trace cum_static_fail ({T[-1]['cum_static_fail']})")
    ok = ok and zf == T[-1]["cum_avid_fail"] and sf == T[-1]["cum_static_fail"]
    P("\nOVERALL: " + ("PASS (internal consistency)" if ok else "FAIL"))
    txt = "\n".join(L); print(txt)
    if out: Path(out).write_text(txt + "\n")
    return 0 if ok else 1

if __name__ == "__main__":
    if sys.argv[1] == "compare": sys.exit(compare(sys.argv[2], sys.argv[3]))
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    sys.exit(report(sys.argv[2], sys.argv[3], sys.argv[4], out))
