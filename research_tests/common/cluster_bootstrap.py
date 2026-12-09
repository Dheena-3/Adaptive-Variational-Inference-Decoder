"""Trajectory-level paired cluster bootstrap confidence intervals (`cluster_bootstrap.py`).

All bootstrap resampling draws independent whole trajectories (blocks/seeds) with
replacement rather than resampling correlated rounds within a trajectory.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence
import numpy as np
from scipy import stats


def _validate_differences(differences: Sequence[float]) -> np.ndarray:
    arr = np.asarray(differences, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"Expected 1D non-empty array of trajectory differences, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values found in trajectory differences")
    return arr


def paired_percentile_bootstrap_ci(
    differences: Sequence[float],
    confidence: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Percentile bootstrap CI over independent paired trajectory units."""
    arr = _validate_differences(differences)
    n = int(arr.size)
    obs_mean = float(np.mean(arr))
    alpha = 1.0 - float(confidence)

    if n < 2 or float(np.std(arr, ddof=1)) < 1e-15:
        return {
            "method": "paired_trajectory_percentile_bootstrap",
            "estimate": obs_mean,
            "confidence_level": float(confidence),
            "confidence_interval": [obs_mean, obs_mean],
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "independent_units": n,
            "degenerate_zero_variance": True,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (0.5 * alpha)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - 0.5 * alpha)))
    return {
        "method": "paired_trajectory_percentile_bootstrap",
        "estimate": obs_mean,
        "confidence_level": float(confidence),
        "confidence_interval": [lo, hi],
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "independent_units": n,
        "degenerate_zero_variance": False,
    }


def paired_bca_bootstrap_ci(
    differences: Sequence[float],
    confidence: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Genuine Bias-Corrected and Accelerated (BCa) trajectory-level bootstrap CI."""
    arr = _validate_differences(differences)
    n = int(arr.size)
    obs_mean = float(np.mean(arr))
    alpha = 1.0 - float(confidence)

    if n < 3 or float(np.std(arr, ddof=1)) < 1e-15:
        return {
            "method": "paired_trajectory_bca_bootstrap",
            "estimate": obs_mean,
            "confidence_level": float(confidence),
            "confidence_interval": [obs_mean, obs_mean],
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "independent_units": n,
            "bias_correction_z0": 0.0,
            "acceleration_a": 0.0,
            "degenerate_zero_variance": True,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)

    # Bias-correction factor z0 (with mid-tie handling for discrete outcomes)
    less_cnt = float(np.sum(boot_means < obs_mean))
    eq_cnt = float(np.sum(boot_means == obs_mean))
    prop_below = (less_cnt + 0.5 * eq_cnt) / float(n_resamples)
    prop_below = float(np.clip(prop_below, 1.0 / (2.0 * n_resamples), 1.0 - 1.0 / (2.0 * n_resamples)))
    z0 = float(stats.norm.ppf(prop_below))

    # Jackknife acceleration over whole trajectories
    jack = np.array([np.mean(np.delete(arr, i)) for i in range(n)], dtype=np.float64)
    jack_bar = float(np.mean(jack))
    diff = jack_bar - jack
    denom = float(np.sum(diff ** 2))
    if denom < 1e-24:
        acc = 0.0
    else:
        acc = float(np.sum(diff ** 3)) / (6.0 * (denom ** 1.5))

    z_lo = float(stats.norm.ppf(0.5 * alpha))
    z_hi = float(stats.norm.ppf(1.0 - 0.5 * alpha))

    def _bca_quantile(z_alpha: float) -> float:
        num = z0 + z_alpha
        den = 1.0 - acc * num
        if abs(den) < 1e-12:
            return 0.5 * alpha if z_alpha < 0 else (1.0 - 0.5 * alpha)
        q = float(stats.norm.cdf(z0 + num / den))
        return float(np.clip(q, 1.0 / float(n_resamples), 1.0 - 1.0 / float(n_resamples)))

    q_lo = _bca_quantile(z_lo)
    q_hi = _bca_quantile(z_hi)
    if q_lo > q_hi:
        q_lo, q_hi = q_hi, q_lo

    ci_lo = float(np.quantile(boot_means, q_lo))
    ci_hi = float(np.quantile(boot_means, q_hi))
    return {
        "method": "paired_trajectory_bca_bootstrap",
        "estimate": obs_mean,
        "confidence_level": float(confidence),
        "confidence_interval": [ci_lo, ci_hi],
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "independent_units": n,
        "bias_correction_z0": float(z0),
        "acceleration_a": float(acc),
        "degenerate_zero_variance": False,
    }
