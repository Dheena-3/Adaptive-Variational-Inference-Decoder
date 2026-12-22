#!/usr/bin/env python3
"""Thursday: Bayes floors, what ambiguity does to a syndrome->class classifier, and hard vs soft labels.

1. Floors: exact Bayes logical-error floor for every scenario (oracle scenarios and the four daemon scenarios).
2. Mixture: a classifier trained on a MIX of noise regimes sees one P(l|s); exact excess over each regime's floor.
3. Finite samples: hard labels (realized class) vs soft labels (oracle posterior of the generating regime),
   excess LER over the mixture-optimal decision versus training-set size.
A 16-syndrome classifier is a lookup table, so the table IS the trained model; this isolates label effects.
"""
import csv, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import simulation.reference.noise_model.coset_oracle as co
import simulation.reference.noise_model.dataset_labels as dl
from run_calibration_daemon_matrix import theta as daemon_theta, SCEN

OUT = ROOT / "tests" / "unit" / "artifacts"
SEED = 6200
joint = lambda th: np.asarray(co.oracle_report(np.asarray(th, float), "X")["joint"]).reshape(16, 2)
ler = lambda J, d: float(sum(J[s, 1 - int(d[s])] for s in range(16)))
opt = lambda J: (J[:, 1] > J[:, 0]).astype(int)


def scenarios():
    sc = {n: co.scenario_theta(n) for n in co.SCENARIOS}
    sc.update({n: daemon_theta(n) for n in SCEN})
    return sc


def floors(sc):
    rows = [dict(scenario=n, floor_percent=100 * joint(t).min(1).sum()) for n, t in sc.items()]
    with open(OUT / "bayes_floors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def mixture(sc, names, weights):
    Js = [joint(sc[n]) for n in names]
    Jm = sum(w * J for w, J in zip(weights, Js))
    d = opt(Jm)
    return dict(names=names, weights=weights, per_regime=[(n, 100 * J.min(1).sum(), 100 * ler(J, d)) for n, J in zip(names, Js)],
                mix_opt=100 * Jm.min(1).sum(), Jm=Jm, Js=Js)


def finite_sample(sc, names, weights, ns, reps):
    rng0 = np.random.default_rng(SEED)
    tab = dl.tables("X")
    Js = [joint(sc[n]) for n in names]
    post = [J / J.sum(1, keepdims=True) for J in Js]
    Jm = sum(w * J for w, J in zip(weights, Js))
    lo = Jm.min(1).sum()
    rows = []
    for n in ns:
        ex = {"hard": [], "soft": []}
        for r in range(reps):
            rng = np.random.default_rng([SEED, n, r])
            k = rng.choice(len(names), size=n, p=weights)
            hard, soft = np.zeros((16, 2)), np.zeros((16, 2))
            for i, nm in enumerate(names):
                m = int((k == i).sum())
                if not m: continue
                pat = dl.sample_errors(sc[nm], m, rng)
                s, l = tab.syn[pat], tab.log[pat]
                np.add.at(hard, (s, l), 1)
                np.add.at(soft, s, post[i][s])
            ex["hard"].append(100 * (ler(Jm, (hard[:, 1] > hard[:, 0]).astype(int)) - lo))
            ex["soft"].append(100 * (ler(Jm, (soft[:, 1] > soft[:, 0]).astype(int)) - lo))
        for kind, v in ex.items():
            v = np.array(v)
            rows.append(dict(mix="+".join(names), weights="/".join(f"{w:g}" for w in weights), N=n, labels=kind,
                             reps=reps, mean_excess_pp=v.mean(), p95_excess_pp=np.quantile(v, .95)))
    return rows


def main():
    sc = scenarios()
    print("=== Bayes floors (exact, % logical error) ===")
    for r in floors(sc): print(f"  {r['scenario']:28s} {r['floor_percent']:.3f}")
    mixes = [(["S2", "S3"], [0.5, 0.5]), (["S2", "S3"], [0.7, 0.3]),
             (["correlated_noise", "alias_single_hot_matched"], [0.5, 0.5])]
    print("\n=== Classifier trained on a mix of regimes (infinite data): excess over each regime's own floor ===")
    for names, w in mixes:
        m = mixture(sc, names, w)
        print(f"  mix {names} weights {w}: mixture-optimal LER {m['mix_opt']:.3f}%")
        for n, fl, got in m["per_regime"]: print(f"     {n:26s} floor {fl:.3f}%  classifier {got:.3f}%  excess {got - fl:+.3f} pp")
    ns = [100, 300, 1000, 3000, 10000, 30000]
    rows = finite_sample(sc, ["S2", "S3"], [0.7, 0.3], ns, 100)
    rows += finite_sample(sc, ["correlated_noise", "alias_single_hot_matched"], [0.7, 0.3], ns, 100)
    with open(OUT / "ml_ambiguity_labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\n=== Finite samples: mean excess over the mixture-optimal LER (pp), 100 repeats ===")
    for r in rows: print(f"  {r['mix']:42s} N={r['N']:6d} {r['labels']:4s} mean {r['mean_excess_pp']:.3f}  p95 {r['p95_excess_pp']:.3f}")


if __name__ == "__main__":
    main()
