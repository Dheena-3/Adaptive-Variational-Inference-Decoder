#!/usr/bin/env python3
"""Re-check the Bayes fields with PER-ROUND noise rates.
Rates are regenerated from each trajectory seed with the repo's generator; the Bayes
calculation itself is the independent one in audit_week3/verify_ambiguity_fields.py.
Run from a checkout of a832073:  python3 verify_bayes_per_round.py --audit DIR_WITH_verify_ambiguity_fields.py --ids IDS.csv"""
import argparse, csv, json, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--audit", required=True); ap.add_argument("--ids", required=True)
a = ap.parse_args(); root = Path.cwd(); sys.path[:0] = [str(root), a.audit]
from verify_ambiguity_fields import joint, floor, post
from scripts.avid_dq.collect_dataset import build_default_trajectory_plan, generate_canonical_stimulus
M = root / "dataset" / "main"; S = {0, 3, 6}
want = {r["record_id"] for r in csv.DictReader(open(a.ids))}
epochs = {j["record_id"]: j["bayes_floor_ler"] for j in map(json.loads, open(M / "avid_dq_true_theta_epochs.jsonl"))}
truth = {}
for r in csv.DictReader(open(M / "avid_dq_truth_targets.csv")):
    truth[r["record_id"]] = (int(r["err_z_mask"]), int(r["err_x_mask"]), float(r["bayes_posterior_p1_z"]))
syn = {r["record_id"]: (int(r["s_x"]), r["valid_x"] == "1") for r in csv.DictReader(open(M / "avid_dq_inputs_shots.csv"))}
stats = {}; cache = {}
for sp in build_default_trajectory_plan():
    b = generate_canonical_stimulus(trial_id=sp.trajectory_id, seed=sp.seed, num_rounds=sp.num_rounds,
        noise_family=sp.generator_family, correlation_strength=sp.correlation_strength, hot_pair_idx=sp.hot_pair_idx,
        readout_flip_prob=sp.readout_flip_prob, dropout_prob=sp.dropout_prob, epoch_size=sp.window_rounds)
    st = stats.setdefault(sp.noise_scenario, dict(rounds=0, same_data=0, ep=0, ep_ok=0, rec=0, rec_ok=0))
    sums = {}
    for ev, tr in zip(b.events, b.truth):
        r = int(ev.round_idx); rid = f"{sp.trajectory_id}_R{r:04d}"; ez, ex, p1 = truth[rid]
        st["rounds"] += 1
        st["same_data"] += (int(tr.err_z_mask), int(tr.err_x_mask), int(ev.s_x)) == (ez, ex, syn[rid][0])
        key = tuple(float(v) for v in tr.true_theta_z_21)
        if key not in cache:
            P = joint(key, S); cache[key] = (P, floor(P))
        P, fl = cache[key]
        ep = f"{sp.trajectory_id}_E{r // sp.window_rounds:02d}"
        sums[ep] = sums.get(ep, 0.0) + fl
        if rid in want and syn[rid][1]:
            st["rec"] += 1; st["rec_ok"] += abs(post(P, int(ev.s_x)) - p1) < 1e-5
    for ep, total in sums.items():
        st["ep"] += 1; st["ep_ok"] += abs(total / sp.window_rounds - epochs[ep]) < 1e-6
ok = True
for k, s in stats.items():
    print(f"{k:11s} same data {s['same_data']}/{s['rounds']}  floor epochs {s['ep_ok']}/{s['ep']}  posteriors {s['rec_ok']}/{s['rec']}")
    ok &= s["same_data"] == s["rounds"] and s["ep_ok"] == s["ep"] and s["rec_ok"] == s["rec"]
print("OVERALL:", "PASS" if ok else "FAIL")
