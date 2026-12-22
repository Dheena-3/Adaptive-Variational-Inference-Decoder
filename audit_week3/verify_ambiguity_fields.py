#!/usr/bin/env python3
"""Independent check of the Bayes / ambiguity fields of avid-dq-v1.0.0.
Recomputes the exact joint P(s,l) of ONE round from the dataset's own per-epoch true Z rates (21 mechanisms:
9 single-qubit + 12 nearest-neighbour pairs) with a 32-state DP, then compares with
   bayes_floor_ler (theta file), bayes_posterior_p1_z, bayes_opt_l_z, is_ambiguous_syndrome_z (truth file).
It tests BOTH logical conventions (parity on {0,3,6} vs {0,1,2}) so the log says which one the Bayes fields use.
No AVID code is imported.   Usage: python3 verify_ambiguity_fields.py --root . --ids ~/task1_out/task1_sample_record_ids.csv"""
import argparse, csv, json, os, sys
XCHK = [[0, 1], [1, 2, 4, 5], [3, 4, 6, 7], [7, 8]]
# Pair order copied from NM_CROSSTALK_PAIRS in software/src/inference/noise_model.cpp (frozen 21-parameter order 9..20)
PAIRS = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8), (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8)]
SETS = {"{0,3,6}": {0, 3, 6}, "{0,1,2}": {0, 1, 2}}
def qs(q): return sum(((1 if q in XCHK[i] else 0) << i) for i in range(4))

def joint(theta, S, pairs=PAIRS):
    """P[s | l<<4] for one round (no readout noise)."""
    P = [0.0] * 32; P[0] = 1.0
    mech = [(theta[q], qs(q) | ((1 if q in S else 0) << 4)) for q in range(9)]
    mech += [(theta[9 + k], (qs(a) ^ qs(b)) | (((1 if a in S else 0) ^ (1 if b in S else 0)) << 4)) for k, (a, b) in enumerate(pairs)]
    for p, e in mech:
        P = [(1 - p) * P[i] + p * P[i ^ e] for i in range(32)]
    return P
def floor(P): return sum(min(P[s], P[s | 16]) for s in range(16))
def readout(P, p):
    """Observed-syndrome joint if each syndrome bit flips independently with prob p."""
    out = [0.0] * 32
    for l in (0, 16):
        for so in range(16):
            for s in range(16):
                f = so ^ s; w = 1.0
                for b in range(4): w *= p if (f >> b) & 1 else 1 - p
                out[l | so] += w * P[l | s]
    return out
def post(P, s):
    d = P[s] + P[s | 16]
    return P[s | 16] / d if d > 0 else float("nan")
def stream(p):
    with open(p, newline="") as f: yield from csv.DictReader(f)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--ids", required=True)
    ap.add_argument("--out", default="."); ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args(); M = os.path.join(a.root, "dataset", "main"); lines = []; res = []
    def info(s=""): lines.append(s)
    def chk(n, ok, d=""): res.append(ok); lines.append(f"[{'PASS' if ok else 'FAIL'}] {n}" + (f" :: {d}" if d else ""))
    want = {r["record_id"] for r in csv.DictReader(open(a.ids))}
    theta = {json.loads(l)["record_id"]: json.loads(l) for l in open(os.path.join(M, "avid_dq_true_theta_epochs.jsonl")) if l.strip()}
    ro = {r["trajectory_id"]: float(r["readout_flip_prob"]) for r in stream(os.path.join(M, "avid_dq_trajectories.csv"))}
    info(f"pair order used (from noise_model.cpp): {PAIRS}")
    # ---- F1: floor per epoch, both conventions
    nF = {k: 0 for k in SETS}; worst = {k: 0.0 for k in SETS}; bys = {}; ex = []
    for t in theta.values():
        for k, S in SETS.items():
            fl = floor(joint(t["true_theta_z_21"], S)); d = abs(fl - t["bayes_floor_ler"]); worst[k] = max(worst[k], d); nF[k] += d < 1e-7
            if k == "{0,3,6}":
                b = bys.setdefault(t.get("noise_scenario", "?"), [0, 0, 0.0]); b[0] += 1; b[1] += d < 1e-7; b[2] = max(b[2], d)
                if d >= 1e-7: ex.append((d, t["record_id"], fl, t["bayes_floor_ler"]))
    info(f"F1 floor over {len(theta)} epochs: matches within 1e-7 {nF}; worst abs diff {worst}")
    info("F1 by regime ({0,3,6}): regime  epochs  matching  worst_abs_diff")
    for k_, (n_, m_, w_) in sorted(bys.items()): info(f"   {k_:12s} {n_:6d} {m_:8d}   {w_:.5f}")
    info("F1 five worst epochs: record_id  recomputed  dataset  diff")
    for d_, r_, fl_, ds_ in sorted(ex, reverse=True)[:5]: info(f"   {r_}  {fl_:.6f}  {ds_:.6f}  {d_:.6f}")
    good_floor = [k for k in SETS if nF[k] == len(theta)]
    chk("F1 bayes_floor_ler recomputes exactly from true_theta_z_21", bool(good_floor), f"convention(s) matching all epochs: {good_floor}")
    # ---- join sampled rows
    I = {r["record_id"]: r for r in stream(os.path.join(M, "avid_dq_inputs_shots.csv")) if r["record_id"] in want}
    T = {r["record_id"]: r for r in stream(os.path.join(M, "avid_dq_truth_targets.csv")) if r["record_id"] in want}
    ids = sorted(set(I) & set(T)); info(f"sampled records joined: {len(ids)}")
    # ---- F2: posterior recomputation, 2 conventions x {no readout, readout}
    sc = {(k, r_): 0 for k in SETS for r_ in ("clean", "readout")}; n = 0; cache = {}; byr = {}
    for rid in ids:
        i, t = I[rid], T[rid]
        if int(i["valid_x"]) != 1: continue
        key = (i["trajectory_id"], int(i["epoch_id"])); th = theta[f"{key[0]}_E{key[1]:02d}"]["true_theta_z_21"]; s = int(i["s_x"]); n += 1
        for k, S in SETS.items():
            if (key, k) not in cache: cache[(key, k)] = joint(th, S)
            P = cache[(key, k)]; p1 = float(t["bayes_posterior_p1_z"])
            sc[(k, "clean")] += abs(post(P, s) - p1) < a.tol
            if k == "{0,3,6}":
                b2 = byr.setdefault(i.get("noise_scenario", "?"), [0, 0]); b2[0] += 1; b2[1] += abs(post(P, s) - p1) < a.tol
            sc[(k, "readout")] += abs(post(readout(P, ro[i["trajectory_id"]]), s) - p1) < a.tol
    info(f"F2 posterior matches within {a.tol} over {n} valid records: {sc}")
    info("F2 by regime ({0,3,6}, clean): regime  records  matching")
    for k_, (n_, m_) in sorted(byr.items()): info(f"   {k_:12s} {n_:6d} {m_:8d}")
    best = max(sc, key=sc.get)
    chk("F2 bayes_posterior_p1_z recomputes exactly", sc[best] == n, f"best model={best} {sc[best]}/{n}")
    info(f"   -> Bayes posterior convention: {best[0]}   (correct-for-checks convention is {{0,3,6}})")
    chk("F2b Bayes fields use the invariant convention {0,3,6}", best[0] == "{0,3,6}" and sc[best] == n)
    # ---- F3, F4 internal consistency
    rows = [(float(T[r]["bayes_posterior_p1_z"]), int(T[r]["bayes_opt_l_z"]), int(T[r]["is_ambiguous_syndrome_z"])) for r in ids]
    bad = sum((p > 0.5) != bool(o) for p, o, _ in rows)
    chk("F3 bayes_opt_l_z == (posterior_p1 > 0.5)", bad == 0, f"mismatches={bad}/{len(rows)}")
    m = [(min(p, 1 - p), am) for p, _, am in rows]
    lo = max([x for x, am in m if am == 0], default=0); hi = min([x for x, am in m if am == 1], default=1)
    info(f"F4 minority-class probability: largest among non-ambiguous={lo:.4f}, smallest among ambiguous={hi:.4f}")
    chk("F4 is_ambiguous_syndrome_z is a threshold on min(p1,1-p1)", lo < hi, f"threshold lies in ({lo:.4f}, {hi:.4f}]" if lo < hi else f"overlap: {sum(1 for x, am in m if am == 0 and x >= hi)} non-flagged above lowest flagged")
    info(f"\nPASS={sum(res)} FAIL={len(res) - sum(res)}\nOVERALL: {'PASS' if all(res) else 'FAIL'}")
    os.makedirs(a.out, exist_ok=True); open(os.path.join(a.out, "task1_ambiguity_log.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); sys.exit(0 if all(res) else 1)
if __name__ == "__main__": main()
