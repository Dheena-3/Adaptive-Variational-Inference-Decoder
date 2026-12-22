#!/usr/bin/env python3
"""Explain the ref_corr / logical-label FAILs of verify_avid_dq_export.py on the same sample."""
import argparse, csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_avid_dq_export as V

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--ids", required=True)
a = ap.parse_args()
want = {r["record_id"] for r in csv.DictReader(open(a.ids))}
M = os.path.join(a.root, "dataset", "main")
I = {r["record_id"]: r for r in V.stream(os.path.join(M, "avid_dq_inputs_shots.csv")) if r["record_id"] in want}
T = {r["record_id"]: r for r in V.stream(os.path.join(M, "avid_dq_truth_targets.csv")) if r["record_id"] in want}
ids = sorted(set(I) & set(T)); print("records:", len(ids))
sides = {"z": dict(e="err_z_mask", c="ref_corr_z", rows=V.XM, stab=V.STAB_FOR_Z_ERR, s="s_x", f="readout_flip_x", v="valid_x", good=[0,3,6], ds=[0,1,2]),
         "x": dict(e="err_x_mask", c="ref_corr_x", rows=V.ZM, stab=V.STAB_FOR_X_ERR, s="s_z", f="readout_flip_z", v="valid_z", good=[0,1,2], ds=[0,3,6])}
for name, d in sides.items():
    R = []
    for rid in ids:
        t, i = T[rid], I[rid]
        e, c = V.to_int(t[d["e"]]), V.to_int(t[d["c"]]); so = int(i[d["s"]]); fl = V.to_int(t[d["f"]]); st = V.syn(e, d["rows"])
        R.append(dict(rid=rid, e=e, c=c, so=so, st=st, fl=fl, val=int(i[d["v"]]), amb=int(t["is_ambiguous_syndrome_z"]), bo=int(t["bayes_opt_l_z"]),
                      cancels_true=V.syn(c, d["rows"]) == st, cancels_obs=V.syn(c, d["rows"]) == so, equiv=(c ^ e) in d["stab"]))
    n = len(R); print(f"\n=== side {name}: ref_corr_{name} vs err_{name}_mask ===")
    print(f"cancels TRUE syndrome     : {sum(r['cancels_true'] for r in R)}/{n}")
    print(f"cancels OBSERVED syndrome : {sum(r['cancels_obs'] for r in R)}/{n}   (H1: corr was built from the observed, readout-flipped syndrome)")
    print(f"observed != true syndrome : {sum(r['so'] != r['st'] for r in R)}/{n}")
    F = [r for r in R if not r["equiv"]]
    print(f"not stabilizer-equivalent : {len(F)}/{n}")
    if F:
        print(f"   of these: cancel observed syndrome {sum(r['cancels_obs'] for r in F)}, cancel true {sum(r['cancels_true'] for r in F)}, "
              f"readout_flip!=0 {sum(r['fl'] != 0 for r in F)}, dropout {sum(r['val'] == 0 for r in F)}, flagged ambiguous {sum(r['amb'] for r in F)}")
        print(f"   of these: observed==true syndrome AND corr cancels it but wrong class (a genuine class flip): "
              f"{sum(r['cancels_true'] and r['so'] == r['st'] for r in F)}")
    if name == "z":
        for tag, qs in (("{0,3,6}", [0,3,6]), ("{0,1,2}", [0,1,2])):
            print(f"bayes_opt_l_z == parity of ref_corr_z on {tag}: {sum(V.par(r['c'], qs) == r['bo'] for r in R)}/{n}")
    print("examples (first 8 failures):")
    for r in F[:8]:
        print(f"  {r['rid']}: err={r['e']:09b} corr={r['c']:09b} s_true={r['st']:04b} s_obs={r['so']:04b} flip={r['fl']} valid={r['val']} amb={r['amb']} bayes_l={r['bo']}")
