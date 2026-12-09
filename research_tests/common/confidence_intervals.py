"""Inferential & Descriptive Confidence Interval Utilities (`confidence_intervals.py`).

Clearly separates trajectory-level paired inferential intervals from pooled shot-level
descriptive binomial Clopper-Pearson bounds (which assume independent shots).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence
import numpy as np
from scipy import stats

from common.cluster_bootstrap import (
    paired_bca_bootstrap_ci,
    paired_percentile_bootstrap_ci,
)


def paired_mean_ci(differences: Sequence[float], confidence: float = 0.95) -> Dict[str, Any]:
    """Paired trajectory-level mean difference and Student-t confidence interval."""
    arr = np.asarray(differences, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"Expected 1D non-empty differences array, got {arr.shape}")
    n = int(arr.size)
    mean_d = float(np.mean(arr))
    if n < 2:
        return {
            "method": "paired_trajectory_student_t",
            "estimate": mean_d,
            "std": 0.0,
            "se": 0.0,
            "confidence_level": float(confidence),
            "confidence_interval": [mean_d, mean_d],
            "independent_units": n,
        }
    sd = float(np.std(arr, ddof=1))
    se = sd / float(np.sqrt(n))
    alpha = 1.0 - float(confidence)
    t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha, df=n - 1))
    return {
        "method": "paired_trajectory_student_t",
        "estimate": mean_d,
        "std": sd,
        "se": float(se),
        "confidence_level": float(confidence),
        "confidence_interval": [mean_d - t_crit * se, mean_d + t_crit * se],
        "independent_units": n,
    }


def pooled_binomial_descriptive_ci(
    failures: int,
    trials: int,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Exact Clopper-Pearson interval on pooled failure counts (descriptive only)."""
    n = int(trials)
    k = int(failures)
    if n <= 0:
        raise ValueError("trials must be > 0")
    if k < 0 or k > n:
        raise ValueError("failures must be in [0, trials]")
    alpha = 1.0 - float(confidence)
    rate = float(k) / float(n)
    low = 0.0 if k == 0 else float(stats.beta.ppf(0.5 * alpha, k, n - k + 1))
    high = 1.0 if k == n else float(stats.beta.ppf(1.0 - 0.5 * alpha, k + 1, n - k))
    return {
        "method": "clopper_pearson_pooled_shot_binomial",
        "descriptive_only": True,
        "assumption": "independent_binomial_shots",
        "failures": k,
        "shots": n,
        "rate": rate,
        "confidence_level": float(confidence),
        "ci95_low": low,
        "ci95_high": high,
    }


def inferential_difference_ci(
    differences: Sequence[float],
    method: str = "bca",
    confidence: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Dispatch paired trajectory inferential CI (`bca`, `percentile`, or `student_t`)."""
    if method == "bca":
        return paired_bca_bootstrap_ci(differences, confidence=confidence, n_resamples=n_resamples, seed=seed)
    if method == "percentile":
        return paired_percentile_bootstrap_ci(differences, confidence=confidence, n_resamples=n_resamples, seed=seed)
    if method == "student_t":
        return paired_mean_ci(differences, confidence=confidence)
    raise ValueError(f"Unsupported CI method: {method}")
