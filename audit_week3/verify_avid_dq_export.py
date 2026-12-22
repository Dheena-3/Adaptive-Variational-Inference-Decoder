#!/usr/bin/env python3
"""Independent verifier for the frozen AVID-DQ export (avid-dq-v1.0.0).

Deliberately imports NOTHING from the AVID repo (no oracle, no dataset_labels.py).
It uses only the d=3 rotated surface-code check matrices written out below.

What it does
  1. Pins: dataset version, generator commit (manifest vs trajectories.csv), repo HEAD.
  2. Re-hashes every file listed in DATASET_MANIFEST.json.
  3. Leakage: inputs file has no truth-only columns.
  4. Full-file checks: round order, s_*_prev chain, one partition per trajectory.
  5. Fixed-seed sample per (partition x noise regime): recompute from the stored error masks
       - syndrome (bit order, readout-flip model),
       - logical class (which parity convention the labels actually follow),
       - joint class encoding,
       - reference-correction validity (same syndrome, differs from error by a stabilizer).
  6. Writes the sampled record IDs and a PASS/FAIL log.

Usage:  python3 verify_avid_dq_export.py --root ~/Codes/avid_m2_frozen
"""
import argparse, collections, csv, hashlib, json, os, random, subprocess, sys

# ---- d=3 rotated surface code, qubit i <-> bit i of every mask --------------------------
XCHK = [[0, 1], [1, 2, 4, 5], [3, 4, 6, 7], [7, 8]]   # X-type checks: detect Z errors
ZCHK = [[0, 1, 3, 4], [2, 5], [3, 6], [4, 5, 7, 8]]   # Z-type checks: detect X errors
def _m(qs): return sum(1 << q for q in qs)
XM = [_m(c) for c in XCHK]
ZM = [_m(c) for c in ZCHK]
def pc(x): return bin(x).count("1")
def syn(err, rows): return sum((pc(err & r) & 1) << i for i, r in enumerate(rows))
def par(err, qs): return pc(err & _m(qs)) & 1
def span(rows):
    out = {0}
    for r in rows: out |= {v ^ r for v in out}
    return out
STAB_FOR_Z_ERR = span(ZM)   # a Z error that is a product of Z-checks is harmless
STAB_FOR_X_ERR = span(XM)
def coset_minw(v, stab): return min(pc(v ^ s) for s in stab)

LOGICAL_Z_REPS = {"{0,3,6}": [0, 3, 6], "{2,5,8}": [2, 5, 8]}      # for Z-error class
LOGICAL_X_REPS = {"{0,1,2}": [0, 1, 2], "{6,7,8}": [6, 7, 8]}      # for X-error class
ALL_REPS = {**LOGICAL_Z_REPS, **LOGICAL_X_REPS}
TRUTH_ONLY = {"err_z_mask", "err_x_mask", "readout_flip_x", "readout_flip_z", "physical_weight_z",
              "physical_weight_x", "logical_z", "logical_x", "joint_logical_class", "ref_corr_z",
              "ref_corr_x", "is_ambiguous_syndrome_z", "bayes_opt_l_z", "bayes_posterior_p1_z"}

def to_int(x):
    x = x.strip()
    return int(x, 16) if x.lower().startswith("0x") else int(x)
def stream(path):
    with open(path, newline="") as f:
        yield from csv.DictReader(f)

class Log:
    def __init__(self): self.lines, self.res = [], []
    def info(self, s=""): self.lines.append(s)
    def check(self, name, status, detail=""):
        self.res.append((name, status))
        self.lines.append(f"[{status:4}] {name}" + (f" :: {detail}" if detail else ""))
    def n(self, s): return sum(1 for _, st in self.res if st == s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="repo root containing dataset/")
    ap.add_argument("--per-cell", type=int, default=100, help="records per (partition, regime)")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--out", default=".")
    ap.add_argument("--split-manifest", default=None)
    a = ap.parse_args()
    D = os.path.join(a.root, "dataset"); M = os.path.join(D, "main")
    L = Log()

    # ---------------- 1. pins -------------------------------------------------------------
    man = json.load(open(os.path.join(D, "DATASET_MANIFEST.json")))
    try:
        head = subprocess.check_output(["git", "-C", a.root, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        head = "unknown"
    L.info("== PINS ==")
    L.info(f"repo HEAD            : {head}")
    L.info(f"dataset_version      : {man.get('dataset_version')}")
    L.info(f"manifest git_commit  : {man.get('git_commit')}")
    L.info(f"manifest artifacts   : {man.get('artifact_count')}")
    L.info(f"python               : {sys.version.split()[0]}   sample seed={a.seed} per_cell={a.per_cell}")
    traj = list(stream(os.path.join(M, "avid_dq_trajectories.csv")))
    tcommits = sorted({r["git_commit"] for r in traj})
    L.info(f"trajectories.csv git_commit values: {tcommits}")
    L.check("pin: dataset_version is avid-dq-v1.0.0", "PASS" if man.get("dataset_version") == "avid-dq-v1.0.0" else "FAIL")
    L.check("pin: manifest commit equals trajectories.csv commit",
            "PASS" if tcommits == [man.get("git_commit")] else "WARN",
            f"manifest={man.get('git_commit')[:8]} trajectories.csv={[c[:8] for c in tcommits]} "
            "(may be two different generator revisions; ask Tirtha which is authoritative)")

    # ---------------- 2. hashes -----------------------------------------------------------
    bad, missing = [], []
    for k, v in man["artifacts"].items():
        p = os.path.join(M, k[5:]) if k.startswith("main/") else os.path.join(D, k)
        if not os.path.isfile(p): missing.append(k); continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h != v["sha256"]: bad.append(k)
    L.check(f"hash: {len(man['artifacts'])} manifest files re-hashed", "PASS" if not bad and not missing else "FAIL",
            f"mismatch={bad[:5]} missing={missing[:5]}")

    # ---------------- 3. leakage ----------------------------------------------------------
    inp_path = os.path.join(M, "avid_dq_inputs_shots.csv")
    tr_path = os.path.join(M, "avid_dq_truth_targets.csv")
    with open(inp_path, newline="") as f: hdr = next(csv.reader(f))
    leak = sorted(set(hdr) & TRUTH_ONLY)
    L.check("leakage: no truth-only column in inputs file", "PASS" if not leak else "FAIL", f"found={leak}")

    # ---------------- 4. full-file checks + sampling pool ---------------------------------
    cells = collections.defaultdict(list)
    last = {}; traj_part = collections.defaultdict(set)
    chain_bad, order_bad, nrows = [], [], 0
    for r in stream(inp_path):
        nrows += 1
        tid, rd = r["trajectory_id"], int(r["round_idx"])
        traj_part[tid].add(r["partition"])
        cells[(r["partition"], r["noise_scenario"])].append(r["record_id"])
        if tid in last:
            prev_rd, px, pz = last[tid]
            if rd != prev_rd + 1: order_bad.append(r["record_id"])
            if int(r["s_x_prev"]) != px or int(r["s_z_prev"]) != pz: chain_bad.append(r["record_id"])
        elif rd != 0: order_bad.append(r["record_id"])
        last[tid] = (rd, int(r["s_x"]), int(r["s_z"]))
    L.info(f"inputs rows read: {nrows}, trajectories: {len(traj_part)}")
    L.check("order: rounds contiguous from 0 in every trajectory (all rows)", "PASS" if not order_bad else "FAIL", f"bad={order_bad[:5]} n={len(order_bad)}")
    L.check("order: s_x_prev/s_z_prev equal previous round's syndrome (all rows)", "PASS" if not chain_bad else "FAIL", f"bad={chain_bad[:5]} n={len(chain_bad)}")
    multi = [t for t, s in traj_part.items() if len(s) != 1]
    L.check("split: each trajectory lies in exactly one partition", "PASS" if not multi else "FAIL", f"bad={multi[:5]}")
    pc_ = collections.Counter(r["partition"] for r in traj)
    L.info(f"trajectory counts per partition: {dict(pc_)}")
    L.check("split: trajectories.csv partitions agree with inputs file",
            "PASS" if all(next(iter(traj_part[r['trajectory_id']])) == r["partition"] for r in traj if r["trajectory_id"] in traj_part) else "FAIL")
    sm = a.split_manifest or os.path.join(a.root, "datasets", "avid_dq_v1", "manifests", "split_manifest.json")
    if os.path.isfile(sm):
        s = json.load(open(sm)); want = {t["trajectory_id"]: p for p, ts in s["partitions"].items() for t in ts}
        got = {r["trajectory_id"]: r["partition"] for r in traj}
        L.check("split: matches split_manifest.json", "PASS" if want == got else "FAIL", f"counts={s.get('counts')}")
    else:
        L.check("split: split_manifest.json present", "WARN", f"not found at {sm}; pass --split-manifest")

    # ---------------- 5. sample -----------------------------------------------------------
    rng = random.Random(a.seed); picked = []
    L.info("\n== SAMPLE CELLS (partition, regime): available -> sampled ==")
    for key in sorted(cells):
        ids = sorted(cells[key]); k = min(a.per_cell, len(ids))
        for rid in rng.sample(ids, k): picked.append((key, rid))
        L.info(f"{key}: {len(ids)} -> {k}")
    sel = {rid: key for key, rid in picked}
    I, T = {}, {}
    for r in stream(inp_path):
        if r["record_id"] in sel: I[r["record_id"]] = r
    for r in stream(tr_path):
        if r["record_id"] in sel: T[r["record_id"]] = r
    L.info(f"sampled {len(sel)} records; found in inputs {len(I)}, in truth {len(T)}")
    L.check("join: every sampled record_id exists in both files", "PASS" if len(I) == len(T) == len(sel) else "FAIL")
    ids = [rid for _, rid in picked if rid in I and rid in T]
    meta_bad = [rid for rid in ids if any(I[rid][c] != T[rid][c] for c in ("trajectory_id", "partition", "seed", "noise_scenario", "round_idx"))]
    L.check("join: metadata agrees between inputs and truth files", "PASS" if not meta_bad else "FAIL", f"bad={meta_bad[:5]}")

    rec = {}
    for rid in ids:
        i, t = I[rid], T[rid]
        rec[rid] = dict(ez=to_int(t["err_z_mask"]), ex=to_int(t["err_x_mask"]), fx=to_int(t["readout_flip_x"]), fz=to_int(t["readout_flip_z"]),
                        sx=int(i["s_x"]), sz=int(i["s_z"]), vx=int(i["valid_x"]), vz=int(i["valid_z"]),
                        lz=int(t["logical_z"]), lx=int(t["logical_x"]), jc=int(t["joint_logical_class"]),
                        cz=to_int(t["ref_corr_z"]), cx=to_int(t["ref_corr_x"]), wz=int(t["physical_weight_z"]), wx=int(t["physical_weight_x"]),
                        amb=int(t["is_ambiguous_syndrome_z"]))
    # ---- syndrome
    for side in ("x", "z"):
        sx_ez = lambda r: syn(r["ez"], XM); sz_ex = lambda r: syn(r["ex"], ZM)
        direct, swap = (sx_ez, sz_ex) if side == "x" else (sz_ex, sx_ez)
        models = {"direct": lambda r: direct(r), "direct^readout_flip": lambda r: direct(r) ^ r["f" + side],
                  "swapped": lambda r: swap(r), "swapped^readout_flip": lambda r: swap(r) ^ r["f" + side]}
        valid = [rid for rid in ids if rec[rid]["v" + side] == 1]
        inval = [rid for rid in ids if rec[rid]["v" + side] == 0]
        score = {m: sum(rec[rid]["s" + side] == f(rec[rid]) for rid in valid) for m, f in models.items()}
        best = max(models, key=lambda m: (score[m], -list(models).index(m)))
        fails = [rid for rid in valid if rec[rid]["s" + side] != models[best](rec[rid])]
        ok = best in ("direct", "direct^readout_flip") and not fails
        L.info(f"syndrome s_{side}: valid rows {len(valid)}, invalid(dropout) rows {len(inval)}, model scores {score}")
        nz = [r for r in inval if rec[r]['s' + side] != 0]
        L.check(f"dropout rows (valid_{side}=0) carry s_{side}=0", "PASS" if not nz else "WARN", f"nonzero={nz[:5]} n={len(nz)} of {len(inval)}")
        L.check(f"syndrome s_{side}: recomputed from err masks (model={best})", "PASS" if ok else "FAIL",
                f"matched {len(valid) - len(fails)}/{len(valid)}; fails={fails[:5]}")
    # ---- logical convention
    def lcands(col, src):
        return {n: sum(par(rec[r][src], q) == rec[r][col] for r in ids) for n, q in ALL_REPS.items()}
    for col, src, good in (("lz", "ez", LOGICAL_Z_REPS), ("lx", "ex", LOGICAL_X_REPS)):
        sc = lcands(col, src); full = [n for n, v in sc.items() if v == len(ids)]
        wrong = [n for n in full if n not in good]
        L.info(f"logical_{col[1]}: parity of {src} over set -> matches {sc} of {len(ids)}")
        if any(n in good for n in full):
            L.check(f"logical_{col[1]}: equals parity of {src} on {[n for n in full if n in good]}", "PASS")
        else:
            L.check(f"logical_{col[1]}: equals parity of {src} on a valid logical operator", "FAIL",
                    f"100% matches only for {full or 'none'}" + (" (set is not a logical operator for this error type: X/Z convention mismatch)" if wrong else ""))
    L.check("logical_z uses the AVID daemon convention (parity on qubits 0,3,6)",
            "PASS" if lcands("lz", "ez")["{0,3,6}"] == len(ids) else "FAIL")
    # ---- joint class
    enc = {"lz+2*lx": lambda r: r["lz"] + 2 * r["lx"], "lx+2*lz": lambda r: r["lx"] + 2 * r["lz"], "lz OR lx": lambda r: r["lz"] | r["lx"]}
    ok_enc = [n for n, f in enc.items() if all(f(rec[r]) == rec[r]["jc"] for r in ids)]
    L.check("joint_logical_class is a deterministic function of logical_z, logical_x", "PASS" if ok_enc else "FAIL", f"encoding={ok_enc}")
    # ---- weights
    wbad = [r for r in ids if pc(rec[r]["ez"]) != rec[r]["wz"] or pc(rec[r]["ex"]) != rec[r]["wx"]]
    L.check("physical_weight_{z,x} equals popcount of error masks", "PASS" if not wbad else "FAIL", f"bad={wbad[:5]} n={len(wbad)}")
    # ---- reference correction: it is a DECODER output built from the OBSERVED syndrome
    for side, e, c, so, rows, stab, good, ds in (("z", "ez", "cz", "sx", XM, STAB_FOR_Z_ERR, [0, 3, 6], [0, 1, 2]),
                                                  ("x", "ex", "cx", "sz", ZM, STAB_FOR_X_ERR, [0, 1, 2], [0, 3, 6])):
        vk = "v" + so[1]
        obs_bad = [r for r in ids if syn(rec[r][c], rows) != rec[r][so]]
        L.check(f"ref_corr_{side}: cancels the OBSERVED syndrome s_{so[1]} (validity of a reference correction)",
                "PASS" if not obs_bad else "FAIL", f"bad={obs_bad[:5]} n={len(obs_bad)}")
        minw = sum(pc(rec[r][c]) == coset_minw(rec[r][c], stab) for r in ids)
        L.info(f"   info: ref_corr_{side} is minimum-weight in its coset for {minw}/{len(ids)} records")
        same = [r for r in ids if syn(rec[r][c], rows) == syn(rec[r][e], rows)]     # observed == true syndrome
        fail_ok = sum(par(rec[r][c] ^ rec[r][e], good) for r in same)
        fail_ds = sum(par(rec[r][c] ^ rec[r][e], ds) for r in same)
        L.info(f"   info: ref_corr_{side} is a decoder output, not the true error: among {len(same)} records where it cancels the true syndrome,"
               f" logical failures = {fail_ok} (correct convention) vs {fail_ds} (parity set the dataset labels use)")

    # ---------------- 6. outputs ----------------------------------------------------------
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "task1_sample_record_ids.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["partition", "noise_regime", "record_id"])
        for (p, n), rid in picked: w.writerow([p, n, rid])
    L.info("\n== SUMMARY ==")
    L.info(f"PASS={L.n('PASS')}  FAIL={L.n('FAIL')}  WARN={L.n('WARN')}")
    L.info("OVERALL: " + ("PASS" if L.n("FAIL") == 0 else "FAIL"))
    open(os.path.join(a.out, "task1_verification_log.txt"), "w").write("\n".join(L.lines) + "\n")
    json.dump({"head": head, "dataset_version": man.get("dataset_version"), "manifest_commit": man.get("git_commit"),
               "results": L.res, "sampled": len(ids)}, open(os.path.join(a.out, "task1_summary.json"), "w"), indent=1)
    print("\n".join(L.lines)); sys.exit(1 if L.n("FAIL") else 0)

if __name__ == "__main__":
    main()
