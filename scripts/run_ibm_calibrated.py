#!/usr/bin/env python3
"""AVID decision rules under noise built from IBM calibration snapshots (SIMULATED, not hardware data).

Run from the repo root:  python3 scripts/run_ibm_calibrated.py
Model: 9 qubits idle for time t, then are read out. Each qubit flips independently:
dephasing (1-exp(-t/T2))/2 in the X basis, combined with that qubit's readout error.
No correlated errors: the calibration snapshot does not provide them.
"""
import sys
from pathlib import Path
import numpy as np
from qiskit_ibm_runtime import fake_provider

sys.path.insert(0, str(Path.cwd()))
from simulation.reference.noise_model.logical_class_distribution import LogicalClassDistributionEngine
from layer3.inference.labeled_fit import fit_rule_a

BACKEND, SETS, SEED = "FakeTorino", 20, 7300
TIMES_US, LABELS = (1, 2, 5), (64, 512)

eng = LogicalClassDistributionEngine("X")
sup = np.asarray(eng.mechanism_supports)
prior = np.where(sup.sum(axis=1) == 1, 0.012, 0.004)
pat = (np.arange(512)[:, None] >> np.arange(9)) & 1
syn = sum((pat[:, c].sum(axis=1) % 2) << i for i, c in enumerate(([0, 1], [1, 2, 4, 5], [3, 4, 6, 7], [7, 8])))
log = pat[:, [0, 3, 6]].sum(axis=1) % 2


def joint_of(q):
    """Exact P(s, l) for independent flip probabilities q on the 9 qubits."""
    p = np.prod(np.where(pat, q, 1 - q), axis=1)
    J = np.zeros((16, 2))
    np.add.at(J, (syn, log), p)
    return J


def err(J, decision):
    return 100 * (1 - J[np.arange(16), decision].sum())


props = getattr(fake_provider, BACKEND)().properties()
good = []
for i in range(len(props.qubits)):
    try:
        T2, r = props.t2(i), props.readout_error(i)
        if T2 > 0 and r < 0.1:
            good.append((T2, r))
    except Exception:
        pass
good = np.array(good)
print(f"{BACKEND}: {len(good)} usable qubits, median T2 {1e6*np.median(good[:,0]):.0f} us, "
      f"median readout error {100*np.median(good[:,1]):.1f}%   ({SETS} random 9-qubit sets)")

for t_us in TIMES_US:
    rng = np.random.default_rng(SEED)
    rows = {}
    for _ in range(SETS):
        sel = good[rng.choice(len(good), 9, replace=False)]
        pz = (1 - np.exp(-t_us * 1e-6 / sel[:, 0])) / 2
        q = pz * (1 - sel[:, 1]) + sel[:, 1] * (1 - pz)
        J = joint_of(q)
        flat = J.ravel() / J.sum()
        res = {"no correction": 100 * J[:, 1].sum(),
               "AVID default rates (no labels)": err(J, eng.compute_joint_distribution(prior).argmax(axis=1))}
        window = rng.multinomial(4096, flat).reshape(16, 2).sum(axis=1)
        for n in LABELS:
            lab = rng.multinomial(n, flat).reshape(16, 2)
            theta = fit_rule_a(lab, window, with_laplace=False)["theta"]
            res[f"Rule A, {n} labels"] = err(J, eng.compute_joint_distribution(theta).argmax(axis=1))
            res[f"lookup table, {n} labels"] = err(J, lab.argmax(axis=1))
        res["floor (best possible)"] = 100 * J.min(axis=1).sum()
        for k, v in res.items():
            rows.setdefault(k, []).append(v)
    print(f"\nidle {t_us} us{'':22s}mean LER %   worst set")
    for k, v in rows.items():
        print(f"  {k:32s}{np.mean(v):8.2f}   {np.max(v):8.2f}")
