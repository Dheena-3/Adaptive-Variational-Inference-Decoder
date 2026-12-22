"""T5  Commit invariants, silent-failure health check and RTL equivalence.
Runs needed: scenario burst_len (11144 rounds, burst 5000 from round 2048), joint_dp_proj, window 256, delays {0, 256, 600, 1500},
N seeds, with trace=true, on the RTL backend AND on a reference backend (C++ mirror or Python model) with identical settings.
Invariants (per run, from the per-epoch trace):
  I1 hw_epoch never decreases and rises by at most 1 per epoch (one pending slot)
  I2 software shadow checksum chain: checksum_after of epoch k equals checksum_before of epoch k+1, unless hw_epoch advanced in between
     (note: hashes last_committed_q78_x/z, not direct active hardware weight-bank readback)
  I3 every landed commit is counted once: the final trace hw_epoch equals weight_bank_commits, except for commits that land in the tail after
     the last epoch's trace entry (at most ceil(tail/W), tail = rounds - epochs*W)
  I4 silent failure: if >= ceil(D/W)+3 epochs are scheduled and no commit ever lands, health_flag must be true
  I5 RTL and reference backends give identical paired failure counts (avid_failures and static_failures) for the same run
  I6 K=3 controllers (static, joint_dp_proj) report bp_core_cycles_mean == 17 (core cycles)"""
import math
import numpy as np
from common import Verdict, make_cli, require_fields

ROUNDS, W = 11144, 256


def jobs(a):
    return [dict(test="T5", scenario="burst_len", mode="joint_dp_proj", seed=s, rounds=ROUNDS, window=W, commit_delay=D, labels=0,
                 burst_start=2048, burst_rounds=5000, trace=True, backends=["verilator_rtl", "reference"])
            for D in (0, 256, 600, 1500) for s in range(a.seed_base, a.seed_base + a.n_seeds)]


def check(rows, a):
    v = Verdict("T5", "commit invariants, health check, RTL equivalence")
    rows = [r for r in rows if r.get("test") == "T5"]
    if not require_fields(rows, ["seed", "commit_delay", "weight_bank_commits", "avid_failures", "static_failures", "backend", "pipeline_commit"], v, "schema"):
        return v
    traced = [r for r in rows if r.get("trace")]
    if not traced: v.add("I1-I4", "INCONCLUSIVE", "no run carries a trace"); 
    else:
        b1 = b2 = b3 = b4 = 0; n4 = 0; explained = 0
        for r in traced:
            t = r["trace"]; hw = [e["hw_epoch"] for e in t]
            d = np.diff(hw) if len(hw) > 1 else np.array([0])
            b1 += int(((d < 0) | (d > 1)).any())
            for k in range(len(t) - 1):
                if t[k]["checksum_after"] != t[k + 1]["checksum_before"]:
                    if t[k + 1]["hw_epoch"] > t[k]["hw_epoch"]: explained += 1
                    else: b2 += 1
            tail = r.get("rounds", ROUNDS) - len(t) * r.get("window", W); allowed = max(0, math.ceil(tail / r.get("window", W)))
            b3 += int(not (0 <= r["weight_bank_commits"] - hw[-1] <= allowed))
            D = r.get("commit_delay", 0); sched = len(t)
            if sched >= math.ceil(D / W) + 3 and r["weight_bank_commits"] <= 1:
                n4 += 1; b4 += int(not r.get("health_flag", False))
        n = len(traced)
        v.add("I1 hw_epoch monotone, +1 max", "FAIL" if b1 else "PASS", f"{b1} of {n} traced runs violate it")
        v.add("I2 shadow checksum chain", "FAIL" if b2 else "PASS", f"{b2} unaccounted software shadow weight changes (checksum changed with no epoch advance); {explained} changes are explained by a commit landing between epochs, which the trace does not record (does not read back active hardware bank)")
        v.add("I3 landed commits counted", "FAIL" if b3 else "PASS", f"{b3} of {n} traced runs: weight_bank_commits differs from the final hw_epoch by more than the commits that can land after the last trace entry")
        if n4 == 0: v.add("I4 silent failure flagged", "PASS", "no run lost all its commits")
        else: v.add("I4 silent failure flagged", "FAIL" if b4 else "PASS", f"{b4} of {n4} runs that never committed after boot did not raise health_flag")
    rtl = {(r["seed"], r.get("commit_delay", 0)): r for r in rows if r["backend"] == "verilator_rtl"}
    ref = {(r["seed"], r.get("commit_delay", 0)): r for r in rows if r["backend"] != "verilator_rtl"}
    keys = sorted(set(rtl) & set(ref))
    if not keys: v.add("I5 paired failure counts match", "INCONCLUSIVE", "no run exists on both an RTL and a reference backend")
    else:
        bad = [k for k in keys if (rtl[k]["avid_failures"], rtl[k]["static_failures"]) != (ref[k]["avid_failures"], ref[k]["static_failures"])]
        v.add("I5 paired failure counts match", "FAIL" if bad else "PASS", f"{len(bad)} of {len(keys)} paired runs differ in avid_failures/static_failures")
    cyc = [r["bp_core_cycles_mean"] for r in rows if "bp_core_cycles_mean" in r and r.get("mode") in ("static", "joint_dp_proj")]
    if not cyc: v.add("I6 core cycles K=3", "INCONCLUSIVE", "bp_core_cycles_mean not reported")
    else: v.add("I6 core cycles K=3", "PASS" if all(abs(c - 17.0) < 0.01 for c in cyc) else "FAIL", f"values {sorted(set(round(c,2) for c in cyc))}")
    return v


if __name__ == "__main__":
    raise SystemExit(make_cli("t5", jobs, check))
