"""Paired Statistical Analysis & Confidence Interval Utilities (`stats_utils.py`).

Delegates to modular cluster bootstrap, CI, and multiple-testing modules while maintaining
compatibility with legacy Group A/B/C/E/F suite callers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple
import numpy as np
from scipy import stats

from common.cluster_bootstrap import (
    paired_bca_bootstrap_ci,
    paired_percentile_bootstrap_ci,
)
from common.confidence_intervals import (
    paired_mean_ci,
    pooled_binomial_descriptive_ci,
)
from common.multiple_testing import holm_bonferroni


def paired_ler_differences(
    control: Sequence[float] | Mapping[str, float],
    treatment: Sequence[float] | Mapping[str, float],
) -> np.ndarray:
    """Return per-trajectory `treatment - control` LER differences with strict matching."""
    if isinstance(control, Mapping) or isinstance(treatment, Mapping):
        if not (isinstance(control, Mapping) and isinstance(treatment, Mapping)):
            raise TypeError("Both control and treatment must be Mappings when matching by ID")
        c_keys = set(control.keys())
        t_keys = set(treatment.keys())
        if c_keys != t_keys:
            raise ValueError(
                f"Unmatched trajectory IDs: missing_in_treatment={sorted(c_keys - t_keys)}, "
                f"missing_in_control={sorted(t_keys - c_keys)}"
            )
        ordered = sorted(c_keys)
        c_arr = np.asarray([float(control[k]) for k in ordered], dtype=np.float64)
        t_arr = np.asarray([float(treatment[k]) for k in ordered], dtype=np.float64)
    else:
        c_arr = np.asarray(control, dtype=np.float64)
        t_arr = np.asarray(treatment, dtype=np.float64)
        if c_arr.shape != t_arr.shape or c_arr.ndim != 1 or c_arr.size < 1:
            raise ValueError(f"Mismatched or empty paired arrays: {c_arr.shape} vs {t_arr.shape}")

    if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(t_arr))):
        raise ValueError("Non-finite LER values in paired comparison")
    return t_arr - c_arr


def _exact_tie_aware_signed_rank(nonzero: np.ndarray) -> Tuple[float, float, bool]:
    """Compute exact two-sided tie-aware signed-rank statistic T and permutation p-value for n<=16."""
    n = int(nonzero.size)
    abs_nz = np.abs(nonzero)
    ranks = stats.rankdata(abs_nz, method="average")
    has_ties = bool(np.unique(np.round(abs_nz, 12)).size < n)
    r_sum = float(np.sum(ranks))
    t_pos = float(np.sum(ranks[nonzero > 0.0]))
    t_obs = float(min(t_pos, r_sum - t_pos))

    masks = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = ((masks >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    s_pos = bits @ ranks
    t_all = np.minimum(s_pos, r_sum - s_pos)
    p_exact = float(np.mean(t_all <= (t_obs + 1e-12)))
    return t_obs, p_exact, has_ties


def paired_wilcoxon(differences: Sequence[float]) -> Dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test with tie-aware exact permutation for small samples."""
    arr = np.asarray(differences, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"Expected 1D non-empty array, got {arr.shape}")
    nonzero = arr[np.abs(arr) > 1e-15]
    if nonzero.size == 0:
        return {
            "hypothesis_test": "wilcoxon_signed_rank",
            "status": "all_zero_differences",
            "statistic": 0.0,
            "p_value": 1.0,
            "n_total": int(arr.size),
            "n_nonzero": 0,
            "has_ties": False,
            "tie_aware_exact": False,
            "fallback_used": False,
            "valid_test": False,
            "note": "All paired differences are zero; no meaningful rank test.",
        }

    abs_nz = np.abs(nonzero)
    has_ties = bool(np.unique(np.round(abs_nz, 12)).size < nonzero.size)

    if nonzero.size <= 16 and (nonzero.size < 6 or has_ties):
        t_obs, p_exact, has_ties = _exact_tie_aware_signed_rank(nonzero)
        status = "small_nonzero_sample_exact" if nonzero.size < 6 else "exact_tie_aware_permutation"
        note = (
            "Low non-zero trajectory count; exact tie-aware signed-rank permutation p-value reported."
            if nonzero.size < 6
            else "Tied non-zero differences in small sample; exact tie-aware signed-rank permutation p-value reported."
        )
        return {
            "hypothesis_test": "wilcoxon_signed_rank_exact",
            "status": status,
            "statistic": float(t_obs),
            "p_value": float(p_exact),
            "n_total": int(arr.size),
            "n_nonzero": int(nonzero.size),
            "has_ties": bool(has_ties),
            "tie_aware_exact": True,
            "fallback_used": False,
            "valid_test": True,
            "note": note,
        }

    res = stats.wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
    return {
        "hypothesis_test": "wilcoxon_signed_rank",
        "status": "ok",
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_total": int(arr.size),
        "n_nonzero": int(nonzero.size),
        "has_ties": bool(has_ties),
        "tie_aware_exact": False,
        "fallback_used": False,
        "valid_test": True,
        "note": "ok",
    }


def calculate_effect_size(
    control: Sequence[float],
    treatment: Sequence[float],
) -> Dict[str, float]:
    """Compute paired trajectory-level absolute difference, absolute reduction, relative reduction, and Cohen dz."""
    c_arr = np.asarray(control, dtype=np.float64)
    t_arr = np.asarray(treatment, dtype=np.float64)
    if c_arr.shape != t_arr.shape or c_arr.ndim != 1 or c_arr.size < 1:
        raise ValueError("control and treatment must be same-length 1D sequences")
    mean_c = float(np.mean(c_arr))
    mean_t = float(np.mean(t_arr))
    diff = t_arr - c_arr
    red = c_arr - t_arr
    abs_diff = float(np.mean(diff))
    abs_red = float(np.mean(red))
    rel_red = 100.0 * abs_red / max(mean_c, 1e-12)
    sd_d = float(np.std(diff, ddof=1)) if diff.size >= 2 else 0.0
    dz = float(abs_red / max(sd_d, 1e-12)) if sd_d > 1e-15 else 0.0
    return {
        "control_ler": mean_c,
        "treatment_ler": mean_t,
        "absolute_ler_difference": abs_diff,
        "absolute_ler_reduction": abs_red,
        "relative_ler_reduction_pct": float(rel_red),
        "cohen_dz": dz,
    }


def compute_paired_ler_ci_and_tests(
    ler_baseline: Sequence[float],
    ler_candidate: Sequence[float],
    num_bootstrap: int = 10000,
    ci_level: float = 0.95,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compute trajectory-level BCa & percentile bootstrap CIs, Student-t CI, and Wilcoxon test."""
    b = np.asarray(ler_baseline, dtype=np.float64)
    c = np.asarray(ler_candidate, dtype=np.float64)
    if b.shape != c.shape or b.ndim != 1 or b.size < 2:
        raise ValueError(f"Expected 1D paired arrays of size >= 2, got {b.shape} vs {c.shape}")

    n = int(b.size)
    reductions = b - c  # positive => candidate reduces LER
    eff = calculate_effect_size(b, c)
    t_ci = paired_mean_ci(reductions, confidence=ci_level)
    bca_ci = paired_bca_bootstrap_ci(reductions, confidence=ci_level, n_resamples=num_bootstrap, seed=seed)
    pct_ci = paired_percentile_bootstrap_ci(reductions, confidence=ci_level, n_resamples=num_bootstrap, seed=seed)
    w_res = paired_wilcoxon(reductions)

    if t_ci["std"] < 1e-15:
        t_stat = 0.0
        p_ttest = 1.0 if abs(eff["absolute_ler_reduction"]) < 1e-15 else 0.0
    else:
        t_res = stats.ttest_rel(b, c)
        t_stat = float(t_res.statistic)
        p_ttest = float(t_res.pvalue)

    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, n, size=(int(num_bootstrap), n))
    boot_b = np.mean(b[boot_idx], axis=1)
    boot_c = np.mean(c[boot_idx], axis=1)
    alpha = 1.0 - float(ci_level)
    boot_rel_pct = 100.0 * (boot_b - boot_c) / np.maximum(boot_b, 1e-12)
    rel_ci_low = float(np.percentile(boot_rel_pct, 100.0 * (0.5 * alpha)))
    rel_ci_high = float(np.percentile(boot_rel_pct, 100.0 * (1.0 - 0.5 * alpha)))

    bca_lo, bca_hi = bca_ci["confidence_interval"]
    pct_lo, pct_hi = pct_ci["confidence_interval"]
    stat_sig = bool((bca_lo > 0.0) and w_res["valid_test"] and (w_res["p_value"] < 0.05))

    return {
        "n_paired_seeds": n,
        "independent_units": n,
        "mean_ler_baseline": eff["control_ler"],
        "mean_ler_candidate": eff["treatment_ler"],
        "mean_delta_ler": eff["absolute_ler_reduction"],
        "absolute_ler_difference": eff["absolute_ler_difference"],
        "std_delta_ler": t_ci["std"],
        "se_delta_ler": t_ci["se"],
        "t_ci95_low": float(t_ci["confidence_interval"][0]),
        "t_ci95_high": float(t_ci["confidence_interval"][1]),
        "boot_ci95_method": "paired_trajectory_bca_bootstrap",
        "boot_ci95_low": float(bca_lo),
        "boot_ci95_high": float(bca_hi),
        "percentile_boot_ci95_low": float(pct_lo),
        "percentile_boot_ci95_high": float(pct_hi),
        "bootstrap_seed": int(seed),
        "bootstrap_resamples": int(num_bootstrap),
        "relative_reduction_pct": eff["relative_ler_reduction_pct"],
        "relative_reduction_ci95_low_pct": rel_ci_low,
        "relative_reduction_ci95_high_pct": rel_ci_high,
        "paired_t_stat": t_stat,
        "p_value_paired_t": p_ttest,
        "hypothesis_test": w_res["hypothesis_test"],
        "hypothesis_test_status": w_res["status"],
        "hypothesis_test_fallback_used": w_res["fallback_used"],
        "wilcoxon_statistic": w_res["statistic"],
        "p_value_wilcoxon": float(w_res["p_value"]),
        "cohen_dz": eff["cohen_dz"],
        "significant_improvement_95pct": stat_sig,
    }


def holm_bonferroni_adjust(p_values: Sequence[float], family_name: str = "legacy_unspecified") -> List[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values cleanly."""
    res = holm_bonferroni(
        p_values,
        family_name=family_name,
        is_exploratory=(family_name == "legacy_unspecified"),
        require_declared_family=False,
    )
    return list(res["adjusted_list"])


def mean_and_ci95(values: Sequence[float]) -> Dict[str, float]:
    """Return sample mean, SD, and 95% t-interval `[ci_low, ci_high]`."""
    res = paired_mean_ci(values, confidence=0.95)
    lo, hi = res["confidence_interval"]
    return {
        "mean": res["estimate"],
        "std": res["std"],
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "half_width": float(0.5 * (hi - lo)),
    }


def clopper_pearson_ci(failures: int, trials: int, alpha: float = 0.05) -> Dict[str, Any]:
    """Descriptive pooled shot-level binomial CI (delegates to confidence_intervals)."""
    return pooled_binomial_descriptive_ci(failures, trials, confidence=1.0 - float(alpha))
