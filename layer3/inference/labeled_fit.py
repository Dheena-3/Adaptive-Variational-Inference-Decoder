"""Rule A inside Layer 3: maximum-likelihood fit of the 21 noise rates to labeled calibration counts.

One likelihood: labeled shots contribute log P(s, l | theta); unlabeled window shots contribute
log P(s | theta) = log sum_l P(s, l | theta). A logit-space pull toward a uniform single-rate prior keeps the
fit finite on directions the data cannot see. This is the same objective as `fit_hybrid` in
tests/unit/test_label_budget.py (the harness result of record); tests/unit/test_calibration_labeled_fit.py
checks the two agree exactly.

Counts only: the function never sees the noise model that generated them.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.optimize import minimize

from simulation.reference.noise_model.logical_class_distribution import LogicalClassDistributionEngine

LAMBDA = 0.5          # inherited from the 32-bin fit, not tuned on the study scenarios
PRIOR_REF = 1.0e4     # prior strength is quoted per 1e4 shots and scales with the shots used
PRIOR_RATE = 0.01
_ENGINE = None


def _engine() -> LogicalClassDistributionEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = LogicalClassDistributionEngine("X")
    return _ENGINE


def _sig(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def fit_rule_a(counts_sl: np.ndarray, window16: np.ndarray, lam: float = LAMBDA,
               max_iter: int = 200, with_laplace: bool = True) -> Dict[str, np.ndarray]:
    """Return theta (21 rates) and, if asked, a Laplace variance per rate (probability scale)."""
    lab = np.asarray(counts_sl, dtype=np.float64)
    win = np.asarray(window16, dtype=np.float64)
    if lab.shape != (16, 2) or win.shape != (16,) or lab.min() < 0 or win.min() < 0:
        raise ValueError("counts_sl must be (16, 2) and window16 (16,), non-negative")
    n = float(lab.sum() + win.sum())
    if n <= 0:
        raise ValueError("no shots to fit")
    eng = _engine()
    z0 = np.log(PRIOR_RATE / (1.0 - PRIOR_RATE)) * np.ones(21)

    def nll(z: np.ndarray) -> float:
        joint = eng.compute_joint_distribution(_sig(z))
        marg = joint.sum(axis=1)
        data = (-(lab * np.log(np.maximum(joint, 1e-300))).sum()
                - (win * np.log(np.maximum(marg, 1e-300))).sum())
        return (data + lam * (n / PRIOR_REF) * np.sum((z - z0) ** 2)) / n

    res = minimize(nll, z0, method="L-BFGS-B", options={"maxiter": max_iter})
    theta = _sig(res.x)
    out: Dict[str, np.ndarray] = {"theta": theta, "success": bool(res.success), "nit": int(res.nit)}
    if with_laplace:
        # Observed information of the full objective n*nll (central differences), inverse -> covariance in logit space.
        h, k = 1e-4, 21
        F = lambda z: n * nll(z)
        H = np.zeros((k, k))
        f0 = F(res.x)
        for i in range(k):
            ei = np.zeros(k); ei[i] = h
            H[i, i] = (F(res.x + ei) - 2 * f0 + F(res.x - ei)) / h ** 2
            for j in range(i + 1, k):
                ej = np.zeros(k); ej[j] = h
                H[i, j] = H[j, i] = (F(res.x + ei + ej) - F(res.x + ei - ej)
                                     - F(res.x - ei + ej) + F(res.x - ei - ej)) / (4 * h ** 2)
        H = 0.5 * (H + H.T) + 1e-9 * np.eye(k)
        cov = np.linalg.inv(H) if np.all(np.linalg.eigvalsh(H) > 0) else np.linalg.pinv(H)
        out["var_prob"] = np.maximum((theta * (1 - theta)) ** 2 * np.diag(cov), 1e-9)
    return out
