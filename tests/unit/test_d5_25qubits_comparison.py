"""Fast regression test locking the V3 distance-5 ([[25,1,5]]) 25-qubit comparison CSV."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = REPO_ROOT / "reports" / "v3_evidence_report" / "data" / "d5_25qubits_comparison.csv"


def test_d5_25qubits_comparison_invariants() -> None:
    assert CSV_PATH.exists(), f"Missing {CSV_PATH}"
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    assert len(rows) == 25
    assert [int(r["qubit"]) for r in rows] == list(range(25))

    s_vals = np.array([float(r["S_pct"]) for r in rows])
    o_vals = np.array([float(r["O_pct"]) for r in rows])
    opt_gain = np.array([float(r["optimal_gain_pct"]) for r in rows])
    pair_lam0 = np.array([float(r["pair_change_lam0_pct"]) for r in rows])
    pair_lam_reg = np.array([float(r["pair_change_lam0005_pct"]) for r in rows])

    assert np.all(s_vals > 0.0)
    assert 0.98 < s_vals.min() < 0.99
    assert 1.16 < s_vals.max() < 1.17
    assert 0.94 < o_vals.min() < 0.95
    assert 1.05 < o_vals.max() < 1.06

    # Optimal gain 100(S-O)/S matches V3 1.0-9.6% (median 6.3%)
    assert abs(opt_gain.min() - 1.012) < 0.01
    assert abs(opt_gain.max() - 9.561) < 0.01
    assert abs(float(np.median(opt_gain)) - 6.328) < 0.01

    # Pair-only change 100(P-S)/S depends on regularization lambda
    assert abs(np.max(np.abs(pair_lam0)) - 4.066) < 0.02
    assert abs(float(pair_lam0[0]) - 4.066) < 0.02
    assert abs(float(pair_lam0[24]) - 4.066) < 0.02
    assert abs(np.max(np.abs(pair_lam_reg)) - 0.350) < 0.02
