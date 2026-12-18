"""Exact logical-class labels for syndrome-to-correction data (d=3 rotated surface code).

Built on the coset oracle. For one basis ("X": X-checks, Z errors; "Z": Z-checks, X errors):
  * a 9-bit error pattern e has syndrome s(e) and logical class l(e); the pair (s, l) names one of 32 cosets
    of 16 patterns each (coset_oracle.coset_structure checks this);
  * a correction c is a CORRECT target for an error e iff c XOR e is a stabilizer, i.e. (s, l)(c) == (s, l)(e).
    So the valid targets for a record are all 16 patterns of its (s, l) coset (stabilizer-equivalent corrections);
  * for each syndrome the label is the whole conditional distribution P(l | s, theta), not only the winner.

Leakage rule: the label tables use the noise model theta and the realized error pattern. They are TRUTH-SIDE
files. The observed side of a record is the syndrome only (see write_dataset).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import simulation.reference.noise_model.coset_oracle as co
from simulation.reference.noise_model.logical_class_distribution import LogicalClassDistributionEngine

AMBIG_MIN = 0.10      # a syndrome is "ambiguous" when the less likely class still has posterior >= this
CONF_MIN = 0.05       # ... and "confident" when it is below this; in between is "moderate"
SCHEMA_VERSION = "dataset-labels-v1"


class _Tables:
    def __init__(self, basis: str):
        self.basis = basis.upper()
        self.eng = LogicalClassDistributionEngine(self.basis)
        _, self.syn, self.log = co._luts(self.eng)                     # per 9-bit pattern
        self.weight = np.array([bin(e).count("1") for e in range(512)])
        self.coset = {(s, l): [e for e in range(512) if self.syn[e] == s and self.log[e] == l]
                      for s in range(16) for l in (0, 1)}
        # reference correction: minimum-weight member of the coset, ties -> smallest integer
        self.reference = {k: min(v, key=lambda e: (self.weight[e], e)) for k, v in self.coset.items()}
        self.masks = np.array([int(sum(int(self.eng.mechanism_supports[m, q]) << q for q in range(9)))
                               for m in range(21)])


_CACHE: Dict[str, _Tables] = {}


def tables(basis: str = "X") -> _Tables:
    b = basis.upper()
    if b not in _CACHE:
        _CACHE[b] = _Tables(b)
    return _CACHE[b]


def realized_label(error_pattern: int, basis: str = "X") -> Dict[str, int]:
    """Syndrome, logical class and coset id of one realized error pattern (truth side)."""
    t = tables(basis)
    s, l = int(t.syn[error_pattern]), int(t.log[error_pattern])
    return dict(syndrome=s, logical_class=l, class_id=2 * s + l)


def label_table(theta, basis: str = "X") -> List[Dict[str, Any]]:
    """One row per syndrome: P(s), P(l|s), MAP class, ambiguity, valid correction targets."""
    t = tables(basis)
    rep = co.oracle_report(np.asarray(theta, float), basis)
    J = np.asarray(rep["joint"]).reshape(16, 2)
    structural = set(co.alias_catalogue(basis)["ambiguous_syndromes"])
    rows = []
    for s in range(16):
        ps = float(J[s].sum())
        p0, p1 = (float(J[s, 0] / ps), float(J[s, 1] / ps)) if ps > 0 else (None, None)
        minor = None if ps <= 0 else min(p0, p1)
        tie = ps > 0 and abs(p0 - p1) < 1e-9
        tier = None if minor is None else ("ambiguous" if minor >= AMBIG_MIN
                                           else "moderate" if minor >= CONF_MIN else "confident")
        rows.append(dict(
            syndrome=s, syndrome_hex=f"0x{s:x}", p_s=ps, p_l0=p0, p_l1=p1,
            map_class=None if ps <= 0 else int(p1 > p0), exact_tie=bool(tie),
            minority_posterior=minor, ambiguity=tier, structurally_aliased=f"0x{s:x}" in structural,
            irreducible_error=float(J[s].min()),
            reference_correction={str(l): int(t.reference[(s, l)]) for l in (0, 1)},
            equivalent_corrections={str(l): [int(e) for e in t.coset[(s, l)]] for l in (0, 1)}))
    return rows


def sample_errors(theta, n: int, rng: np.random.Generator, basis: str = "X") -> np.ndarray:
    """n independent rounds: each of the 21 mechanisms fires with probability theta_m; patterns XOR."""
    t = tables(basis)
    fire = rng.random((n, 21)) < np.asarray(theta, float)[None, :]
    pat = np.zeros(n, dtype=np.int64)
    for m in range(21):
        pat ^= np.where(fire[:, m], t.masks[m], 0)
    return pat


def write_dataset(outdir, scenario: str, n: int, seed: int, basis: str = "X", theta=None) -> Dict[str, Any]:
    """Two files, so observed data and truth can never be mixed up by accident:
      observed.csv      record_id, trajectory_id, scenario, basis, seed, syndrome            (decoder input side)
      labels_truth.csv  record_id, error_pattern, logical_class, class_id, p_l0, p_l1, map_class,
                        ambiguity, reference_correction (true class), reference_correction_map  (truth side)
    plus label_table.json (the per-syndrome table)."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    th = co.scenario_theta(scenario) if theta is None else np.asarray(theta, float)
    t, tab = tables(basis), label_table(th, basis)
    rng = np.random.default_rng([seed, 0xA11A5])
    pat = sample_errors(th, n, rng, basis)
    with open(out / "observed.csv", "w", newline="") as fo, open(out / "labels_truth.csv", "w", newline="") as ft:
        wo, wt = csv.writer(fo), csv.writer(ft)
        wo.writerow(["record_id", "trajectory_id", "scenario", "basis", "seed", "syndrome"])
        wt.writerow(["record_id", "error_pattern", "logical_class", "class_id", "p_l0", "p_l1", "map_class",
                     "ambiguity", "reference_correction", "reference_correction_map"])
        for i, e in enumerate(pat):
            r = realized_label(int(e), basis)
            row = tab[r["syndrome"]]
            rid = f"{scenario}-{basis}-{seed}-{i:07d}"
            wo.writerow([rid, f"{scenario}-{basis}-{seed}", scenario, basis, seed, r["syndrome"]])
            wt.writerow([rid, int(e), r["logical_class"], r["class_id"], f"{row['p_l0']:.12g}",
                         f"{row['p_l1']:.12g}", row["map_class"], row["ambiguity"],
                         row["reference_correction"][str(r["logical_class"])],
                         row["reference_correction"][str(row["map_class"])]])
    meta = dict(schema=SCHEMA_VERSION, scenario=scenario, basis=basis, n=n, seed=seed, theta=[float(x) for x in th],
                logical_convention="parity_q0_q3_q6", ambiguity_thresholds=dict(ambiguous=AMBIG_MIN, moderate=CONF_MIN),
                bayes_floor_percent=100 * sum(r["irreducible_error"] for r in tab), table=tab)
    (out / "label_table.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", default="S2", choices=list(co.SCENARIOS))
    ap.add_argument("--basis", default="X", choices=["X", "Z"])
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=6000)
    ap.add_argument("--out", default="datasets/oracle_labels")
    a = ap.parse_args(argv)
    m = write_dataset(Path(a.out) / f"{a.scenario}_{a.basis}", a.scenario, a.n, a.seed, a.basis)
    print(f"{a.scenario}/{a.basis}: {a.n} records, Bayes floor {m['bayes_floor_percent']:.3f}% -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
