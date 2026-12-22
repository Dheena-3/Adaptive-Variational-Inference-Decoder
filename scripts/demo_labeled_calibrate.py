#!/usr/bin/env python3
"""Show that Layer 3 calibrate() really uses the labels.

Two noise worlds give the SAME syndrome histogram but need opposite decisions at 0x4 (S2: Z4Z5 pair burst,
S3: Z3 single burst). A syndrome-only calibration cannot tell them apart; labeled calibration can.
Run: python3 scripts/demo_labeled_calibrate.py
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import simulation.reference.noise_model.coset_oracle as co
from layer3.inference.calibration import CalibrationEngine

W = 4096
J = {n: np.asarray(co.oracle_report(co.scenario_theta(n), "X")["joint"]).reshape(16, 2) for n in ("S2", "S3")}
floor = {n: 100 * J[n].min(1).sum() for n in J}
print(f"window histograms identical in both worlds: max |P_S2(s) - P_S3(s)| = {np.abs(J['S2'].sum(1) - J['S3'].sum(1)).max():.1e}")
win = np.round(J["S2"].sum(1) * W).astype(int)                 # the one histogram both worlds produce
synd = np.repeat(np.arange(16), win).astype(np.uint8)
eng = CalibrationEngine()


def labels(world, n, flip, rng):
    c = rng.multinomial(n, J[world].ravel() / J[world].sum()).reshape(16, 2)
    if flip:
        k = rng.binomial(c, flip)
        c = c - k + k[:, ::-1]
    return c


def ler(theta, world):
    d = np.argmax(np.asarray(co.oracle_report(np.clip(theta, 1e-6, .49), "X")["joint"]).reshape(16, 2), axis=1)
    return 100 * sum(J[world][s, 1 - d[s]] for s in range(16)), d[4]


def row(tag, rec):
    th = np.array(rec.posterior_mean_21)
    out = [f"{tag:34s} status={rec.status:8s}"]
    for w in ("S2", "S3"):
        l, d4 = ler(th, w)
        out.append(f"{w}: decision@0x4={d4} LER={l:5.2f}% (floor {floor[w]:.2f}%)")
    print("  ".join(out))


print("\n--- 1. syndrome-only: same input, so the same answer in both worlds ---")
rec0 = eng.calibrate(synd, synd, ["demo"], shot_budget=W, timeout_ms=1e9)
row("no labels", rec0)
print("\n--- 2. labeled calibrate(counts_sl=...), labels drawn from each world ---")
for n in (64, 256, 512):
    for w in ("S2", "S3"):
        rec = eng.calibrate(synd, synd, ["demo"], shot_budget=W, timeout_ms=1e9,
                            counts_sl=labels(w, n, 0.0, np.random.default_rng([6300, n, ord(w[1])])), label_seed=6300)
        print(f"labels from {w}, N={n:3d}:", end=" ")
        row("", rec)
print("\n--- 3. same, 3% of labels flipped (estimator not told) ---")
for w in ("S2", "S3"):
    rec = eng.calibrate(synd, synd, ["demo"], shot_budget=W, timeout_ms=1e9, label_flip_prob=0.03,
                        counts_sl=labels(w, 512, 0.03, np.random.default_rng([6301, ord(w[1])])))
    print(f"labels from {w}, N=512, flip 3%:", end=" "); row("", rec)
print("\n--- 4. what the record carries ---")
d = eng.calibrate(synd, synd, ["demo"], shot_budget=W, timeout_ms=1e9,
                  counts_sl=labels("S3", 256, 0.0, np.random.default_rng(1)), label_seed=6300, label_flip_prob=0.0).to_contract_dict()
print({k: d[k] for k in ("status", "shot_count", "input_hash")})
print("labels:", {k: (v if k != "counts_sl" else f"16x2 table, sum={sum(map(sum, v))}") for k, v in d["labels"].items()})
print("variance range over the 21 rates: %.1e .. %.1e (large = the data cannot pin that rate down)" % (
    min(d["posterior"]["var_21"]), max(d["posterior"]["var_21"])))
