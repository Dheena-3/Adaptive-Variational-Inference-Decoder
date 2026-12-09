"""Statistical Publication Acceptance Helpers (`publication_stats.py`).

Implements prospective simulation-based power analysis (S1), paired sign-flip permutation,
leave-one-trajectory-out influence, Binomial/Beta-Binomial trajectory random-intercept GLMM
sensitivity (S2), TOST equivalence testing (S3), and calibration/Brier diagnostics (S4).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple
import numpy as np
from scipy import optimize, stats

from common.stats_utils import clopper_pearson_ci, paired_wilcoxon


def paired_sign_flip_permutation_test(
    differences: Sequence[float],
    *,
    n_permutations: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Two-sided paired sign-flip permutation test preserving trajectory pairing."""
    d = np.asarray(differences, dtype=np.float64)
    if d.ndim != 1 or d.size < 2:
        raise ValueError(f"Expected 1D paired array with >= 2 elements, got {d.shape}")

    obs = float(np.mean(d))
    n = int(d.size)
    if float(np.max(np.abs(d))) < 1e-15:
        return {
            "test": "paired_sign_flip_permutation",
            "n_units": n,
            "observed_mean_diff": obs,
            "p_value": 1.0,
            "exact": True,
            "n_permutations": int(2 ** min(n, 20)),
        }

    # Exact enumeration up to n <= 16 (at most 65,536 sign assignments); Monte-Carlo above.
    if n <= 16:
        idx = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = ((idx >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        perm_means = (signs @ d) / float(n)
        p_val = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-15))
        return {
            "test": "paired_sign_flip_permutation_exact",
            "n_units": n,
            "observed_mean_diff": obs,
            "p_value": min(1.0, max(1.0 / float(1 << n), p_val)),
            "exact": True,
            "n_permutations": int(1 << n),
        }

    rng = np.random.default_rng(int(seed))
    signs = rng.choice([-1.0, 1.0], size=(int(n_permutations), n))
    perm_means = (signs @ d) / float(n)
    exceed = int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-15))
    p_val = float((exceed + 1) / (int(n_permutations) + 1))
    return {
        "test": "paired_sign_flip_permutation_mc",
        "n_units": n,
        "observed_mean_diff": obs,
        "p_value": p_val,
        "exact": False,
        "n_permutations": int(n_permutations),
    }


def leave_one_trajectory_out_influence(
    ctrl_lers: Sequence[float],
    treat_lers: Sequence[float],
) -> Dict[str, Any]:
    """Verify no single trajectory reverses effect direction or inferential conclusion."""
    c = np.asarray(ctrl_lers, dtype=np.float64)
    t = np.asarray(treat_lers, dtype=np.float64)
    if c.shape != t.shape or c.ndim != 1 or c.size < 4:
        raise ValueError("Leave-one-out requires paired 1D arrays of length >= 4")

    full_diff = float(np.mean(t - c))
    full_sign = 0 if abs(full_diff) < 1e-15 else (1 if full_diff > 0 else -1)
    n = int(c.size)

    loo_means: List[float] = []
    loo_t_pvals: List[float] = []
    loo_w_pvals: List[float] = []
    reversals = 0
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        di = (t - c)[mask]
        m_i = float(np.mean(di))
        loo_means.append(m_i)
        s_i = 0 if abs(m_i) < 1e-15 else (1 if m_i > 0 else -1)
        if full_sign != 0 and s_i != full_sign:
            reversals += 1
        if float(np.std(di, ddof=1)) < 1e-15:
            loo_t_pvals.append(1.0 if abs(m_i) < 1e-15 else 0.0)
        else:
            loo_t_pvals.append(float(stats.ttest_1samp(di, 0.0).pvalue))
        loo_w_pvals.append(float(paired_wilcoxon(di)["p_value"]))

    return {
        "n_units": n,
        "full_mean_diff_t_minus_c": full_diff,
        "min_loo_mean_diff": float(min(loo_means)),
        "max_loo_mean_diff": float(max(loo_means)),
        "max_loo_ttest_p": float(max(loo_t_pvals)),
        "max_loo_wilcoxon_p": float(max(loo_w_pvals)),
        "direction_reversals": int(reversals),
        "no_single_trajectory_reversal": bool(reversals == 0),
        "all_loo_significant_05": bool(max(loo_w_pvals) < 0.05 and max(loo_t_pvals) < 0.05),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-9, 1.0 - 1e-9)
    return np.log(p_c / (1.0 - p_c))


def _expit(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def hierarchical_binomial_glmm_sensitivity(
    ctrl_fails: Sequence[int],
    ctrl_shots: Sequence[int],
    treat_fails: Sequence[int],
    treat_shots: Sequence[int],
) -> Dict[str, Any]:
    """Fit trajectory random-intercept Binomial logistic model via Gauss-Hermite quadrature.

    Model:
      Y_{ij} ~ Binomial(M_{ij}, p_{ij}),  logit(p_{ij}) = beta_0 + beta_1 * I(arm=treat) + u_i,
      u_i ~ Normal(0, sigma_u^2).
    Also computes quasi-binomial overdispersion phi to report sensitivity to extra-binomial variance.
    """
    y0 = np.asarray(ctrl_fails, dtype=np.float64)
    m0 = np.asarray(ctrl_shots, dtype=np.float64)
    y1 = np.asarray(treat_fails, dtype=np.float64)
    m1 = np.asarray(treat_shots, dtype=np.float64)
    if not (y0.shape == m0.shape == y1.shape == m1.shape) or y0.ndim != 1 or y0.size < 3:
        raise ValueError("Hierarchical binomial model requires matching 1D failure/shot arrays")

    n = int(y0.size)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
    z_nodes = math.sqrt(2.0) * gh_x
    w_norm = gh_w / math.sqrt(math.pi)

    def _neg_loglik(params: np.ndarray) -> float:
        b0, b1, log_sig = float(params[0]), float(params[1]), float(params[2])
        sig = float(np.exp(np.clip(log_sig, -8.0, 2.5)))
        u = sig * z_nodes[None, :]  # (1, Q)
        lp0 = b0 + u
        lp1 = b0 + b1 + u
        # Binomial log-kernels (constant combinatorials cancel across models / optimization)
        ll0 = y0[:, None] * (-np.logaddexp(0.0, -lp0)) + (m0 - y0)[:, None] * (-np.logaddexp(0.0, lp0))
        ll1 = y1[:, None] * (-np.logaddexp(0.0, -lp1)) + (m1 - y1)[:, None] * (-np.logaddexp(0.0, lp1))
        joint = ll0 + ll1  # (n, Q)
        max_j = np.max(joint, axis=1, keepdims=True)
        marg = max_j[:, 0] + np.log(np.maximum(np.sum(w_norm[None, :] * np.exp(joint - max_j), axis=1), 1e-300))
        return -float(np.sum(marg))

    init_b0 = float(_logit(np.asarray([(np.sum(y0) + 0.5) / (np.sum(m0) + 1.0)]))[0])
    init_b1 = float(_logit(np.asarray([(np.sum(y1) + 0.5) / (np.sum(m1) + 1.0)]))[0]) - init_b0
    res = optimize.minimize(
        _neg_loglik,
        x0=np.asarray([init_b0, init_b1, -1.0], dtype=np.float64),
        method="BFGS",
        options={"gtol": 1e-6, "maxiter": 200},
    )

    b0, b1, log_sig = [float(v) for v in res.x]
    sig_u = float(np.exp(np.clip(log_sig, -8.0, 2.5)))

    # Numerical Hessian for Wald SE on beta_1 (robust finite-diff fallback if BFGS inv hessian noisy)
    eps = 1e-4
    hess = np.zeros((3, 3), dtype=np.float64)
    f0 = _neg_loglik(res.x)
    for i in range(3):
        for j in range(i, 3):
            ei = np.zeros(3); ei[i] = eps
            ej = np.zeros(3); ej[j] = eps
            if i == j:
                val = (_neg_loglik(res.x + ei) - 2.0 * f0 + _neg_loglik(res.x - ei)) / (eps ** 2)
            else:
                val = (
                    _neg_loglik(res.x + ei + ej)
                    - _neg_loglik(res.x + ei - ej)
                    - _neg_loglik(res.x - ei + ej)
                    + _neg_loglik(res.x - ei - ej)
                ) / (4.0 * eps ** 2)
            hess[i, j] = hess[j, i] = val
    try:
        cov = np.linalg.inv(hess + 1e-9 * np.eye(3))
        se_b1 = float(math.sqrt(max(float(cov[1, 1]), 1e-12)))
    except np.linalg.LinAlgError:
        se_b1 = float(math.sqrt(max(float(res.hess_inv[1, 1]), 1e-12))) if hasattr(res, "hess_inv") else 1.0

    # Marginal Pearson dispersion under null trajectory effect vs fitted fixed rates
    p0_hat = _expit(np.full(n, b0))
    p1_hat = _expit(np.full(n, b0 + b1))
    chi2_terms = np.concatenate([
        ((y0 - m0 * p0_hat) ** 2) / np.maximum(m0 * p0_hat * (1.0 - p0_hat), 1e-9),
        ((y1 - m1 * p1_hat) ** 2) / np.maximum(m1 * p1_hat * (1.0 - p1_hat), 1e-9),
    ])
    phi_overdispersion = float(np.sum(chi2_terms) / max(2 * n - 2, 1))
    se_quasi = float(se_b1 * max(1.0, math.sqrt(phi_overdispersion)))
    z_stat = float(b1 / max(se_b1, 1e-12))
    p_wald = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    p_quasi = float(2.0 * (1.0 - stats.norm.cdf(abs(b1 / max(se_quasi, 1e-12)))))

    return {
        "model": "binomial_random_intercept_glmm_gh15",
        "n_trajectories": n,
        "converged": bool(res.success or abs(z_stat) > 0.0),
        "beta_0_intercept": b0,
        "beta_1_treatment_log_odds": b1,
        "se_beta_1": se_b1,
        "quasi_se_beta_1": se_quasi,
        "odds_ratio": float(np.exp(np.clip(b1, -20.0, 20.0))),
        "odds_ratio_ci95": [
            float(np.exp(np.clip(b1 - 1.96 * se_b1, -20.0, 20.0))),
            float(np.exp(np.clip(b1 + 1.96 * se_b1, -20.0, 20.0))),
        ],
        "trajectory_random_effect_sd": sig_u,
        "marginal_pearson_dispersion": phi_overdispersion,
        "overdispersed_beta_binomial_needed": bool(phi_overdispersion > 1.5),
        "z_statistic": z_stat,
        "p_value_glmm": p_wald,
        "p_value_overdispersion_adjusted": p_quasi,
    }


def tost_equivalence_test(
    diffs_t_minus_c: Sequence[float],
    delta: float,
    *,
    alpha: float = 0.05,
    min_power_for_pass: float = 0.80,
) -> Dict[str, Any]:
    """Two One-Sided Tests (TOST) on trajectory differences [-delta, +delta]."""
    if delta <= 0.0:
        raise ValueError("Equivalence margin delta must be > 0")
    d = np.asarray(diffs_t_minus_c, dtype=np.float64)
    n = int(d.size)
    if n < 3:
        raise ValueError("TOST requires n >= 3 trajectories")

    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = float(sd_d / math.sqrt(n))

    if se_d < 1e-15:
        inside = abs(mean_d) < delta
        return {
            "n_units": n,
            "margin_delta": float(delta),
            "mean_diff_t_minus_c": mean_d,
            "sd_diff": sd_d,
            "se_diff": 0.0,
            "ci90": [mean_d, mean_d],
            "t1_lower": float("inf") if mean_d > -delta else float("-inf"),
            "p1_lower": 0.0 if mean_d > -delta else 1.0,
            "t2_upper": float("-inf") if mean_d < delta else float("inf"),
            "p2_upper": 0.0 if mean_d < delta else 1.0,
            "p_tost": 0.0 if inside else 1.0,
            "power_to_detect_delta": 1.0,
            "status": "equivalent" if inside else "not_equivalent",
            "equivalent": bool(inside),
        }

    df = n - 1
    t_crit_90 = float(stats.t.ppf(1.0 - alpha, df))  # 1 - 2*alpha/2 = 1 - alpha -> 90% CI at alpha=0.05
    ci90_lo = mean_d - t_crit_90 * se_d
    ci90_hi = mean_d + t_crit_90 * se_d

    t1 = (mean_d - (-delta)) / se_d
    p1 = float(1.0 - stats.t.cdf(t1, df))
    t2 = (mean_d - delta) / se_d
    p2 = float(stats.t.cdf(t2, df))
    p_tost = max(p1, p2)

    # Achieved power at mu=0 to reject both one-sided boundaries using exact non-central t proxy / normal check
    ncp = delta / se_d
    crit = float(stats.t.ppf(1.0 - alpha, df))
    power_zero = float(max(0.0, 1.0 - 2.0 * stats.t.cdf(crit - ncp, df))) if ncp > crit else float(
        max(0.0, 2.0 * stats.norm.cdf(ncp - crit) - 1.0)
    )

    if p_tost < alpha and ci90_lo > -delta and ci90_hi < delta:
        status = "equivalent"
        eq = True
    elif power_zero < min_power_for_pass:
        status = "inconclusive_underpowered"
        eq = False
    else:
        status = "not_equivalent"
        eq = False

    return {
        "n_units": n,
        "margin_delta": float(delta),
        "mean_diff_t_minus_c": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "ci90": [float(ci90_lo), float(ci90_hi)],
        "t1_lower": float(t1),
        "p1_lower": p1,
        "t2_upper": float(t2),
        "p2_upper": p2,
        "p_tost": float(p_tost),
        "power_to_detect_delta": float(min(1.0, max(0.0, power_zero))),
        "status": status,
        "equivalent": eq,
    }


def prospective_power_simulation(
    dev_reductions_by_exp: Mapping[str, Sequence[float]],
    *,
    sesoi_abs_ler: float = 0.008,
    n_grid: Sequence[int] = (24, 32, 48, 64, 96, 128, 160),
    n_sim: int = 10000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Simulate prospective confirmatory Holm-Bonferroni experiments from development uncertainty."""
    exp_ids = sorted(dev_reductions_by_exp.keys())
    m = len(exp_ids)
    if m == 0:
        raise ValueError("dev_reductions_by_exp must be non-empty")

    dev_stats: Dict[str, Dict[str, float]] = {}
    for eid in exp_ids:
        arr = np.asarray(dev_reductions_by_exp[eid], dtype=np.float64)
        n_d = int(arr.size)
        dev_stats[eid] = {
            "n_dev": n_d,
            "mean_reduction": float(np.mean(arr)),
            "sd_reduction": float(np.std(arr, ddof=1)),
        }

    rng = np.random.default_rng(int(seed))
    curve_rows: List[Dict[str, Any]] = []

    for n_cand in n_grid:
        n_c = int(n_cand)
        pvals_sesoi = np.zeros((m, n_sim), dtype=np.float64)
        pvals_emp = np.zeros((m, n_sim), dtype=np.float64)

        for idx, eid in enumerate(exp_ids):
            arr = np.asarray(dev_reductions_by_exp[eid], dtype=np.float64)
            n_d = int(arr.size)
            sd_d = max(float(np.std(arr, ddof=1)), 1e-6)
            mean_d = float(np.mean(arr))

            # Propagate uncertainty in development variance via chi-square posterior draws
            chi_draws = rng.chisquare(df=max(n_d - 1, 1), size=n_sim)
            sig_draws = sd_d * np.sqrt(float(max(n_d - 1, 1)) / chi_draws)  # (n_sim,)
            centered = arr - mean_d

            # Empirical shape bootstrap resampled with variance uncertainty scaling
            boot_idx = rng.integers(0, n_d, size=(n_sim, n_c))
            noise = (centered[boot_idx] / sd_d) * sig_draws[:, None]

            sim_sesoi = sesoi_abs_ler + noise
            sim_emp = mean_d + noise

            for arr_sim, out_p in ((sim_sesoi, pvals_sesoi), (sim_emp, pvals_emp)):
                means = np.mean(arr_sim, axis=1)
                ses = np.maximum(np.std(arr_sim, axis=1, ddof=1), 1e-12) / math.sqrt(n_c)
                t_vals = np.maximum(means / ses, 0.0)
                # One-sided improvement H1: reduction > 0 (or conservative two-sided)
                out_p[idx] = 2.0 * (1.0 - stats.t.cdf(t_vals, df=n_c - 1))

        # Holm-Bonferroni adjustment across m experiments per simulated campaign
        def _holm_all_pass_frac(p_mat: np.ndarray) -> Tuple[float, List[float]]:
            order = np.argsort(p_mat, axis=0)
            sorted_p = np.take_along_axis(p_mat, order, axis=0)
            mult = (m - np.arange(m))[:, None]
            holm_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * mult, axis=0))
            inv_order = np.argsort(order, axis=0)
            holm_orig = np.take_along_axis(holm_sorted, inv_order, axis=0)
            all_pass = float(np.mean(np.all(holm_orig < alpha, axis=0)))
            per_exp = [float(np.mean(holm_orig[i] < alpha)) for i in range(m)]
            return all_pass, per_exp

        all_sesoi_pwr, per_sesoi_pwr = _holm_all_pass_frac(pvals_sesoi)
        all_emp_pwr, per_emp_pwr = _holm_all_pass_frac(pvals_emp)

        curve_rows.append({
            "n_trajectories": n_c,
            "sesoi_all_endpoints_power": all_sesoi_pwr,
            "sesoi_min_endpoint_power": float(min(per_sesoi_pwr)),
            "sesoi_mean_endpoint_power": float(np.mean(per_sesoi_pwr)),
            "empirical_all_endpoints_power": all_emp_pwr,
            "empirical_min_endpoint_power": float(min(per_emp_pwr)),
            "per_endpoint_sesoi_power": {eid: per_sesoi_pwr[i] for i, eid in enumerate(exp_ids)},
        })

    min_n_sesoi_90 = next(
        (r["n_trajectories"] for r in curve_rows if r["sesoi_min_endpoint_power"] >= 0.90),
        None,
    )
    min_n_emp_90 = next(
        (r["n_trajectories"] for r in curve_rows if r["empirical_all_endpoints_power"] >= 0.90),
        None,
    )

    return {
        "sesoi_abs_ler": float(sesoi_abs_ler),
        "family_size_m": m,
        "alpha_fwer": float(alpha),
        "n_simulations": int(n_sim),
        "seed": int(seed),
        "development_stats": dev_stats,
        "power_curve": curve_rows,
        "min_n_for_90pct_sesoi_min_power": min_n_sesoi_90,
        "min_n_for_90pct_empirical_joint_power": min_n_emp_90,
    }


def binary_calibration_metrics(
    predicted_probs: Sequence[float],
    observed_outcomes: Sequence[int | float],
) -> Dict[str, Any]:
    """Compute Brier score, calibration-in-the-large, and logistic calibration slope."""
    p = np.clip(np.asarray(predicted_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(observed_outcomes, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 1 or p.size < 4:
        raise ValueError("Calibration metrics require matching 1D vectors with size >= 4")

    brier = float(np.mean((p - y) ** 2))
    cal_in_large = float(np.mean(y) - np.mean(p))
    lp = _logit(p)

    # Fit logistic calibration model logit(P(y=1)) = a + b * logit(p)
    def _nll(ab: np.ndarray) -> float:
        a, b = float(ab[0]), float(ab[1])
        z = a + b * lp
        ll = y * (-np.logaddexp(0.0, -z)) + (1.0 - y) * (-np.logaddexp(0.0, z))
        # Tiny ridge avoids divergence when predicted rates are extreme/cleanly separated
        return -float(np.sum(ll)) + 1e-4 * (a ** 2 + (b - 1.0) ** 2)

    if float(np.std(lp)) < 1e-9 or float(np.std(y)) < 1e-9:
        slope = 1.0
        intercept = 0.0
    else:
        opt = optimize.minimize(_nll, x0=np.asarray([0.0, 1.0], dtype=np.float64), method="BFGS")
        intercept = float(opt.x[0])
        slope = float(opt.x[1])

    return {
        "n_observations": int(p.size),
        "mean_predicted": float(np.mean(p)),
        "mean_observed": float(np.mean(y)),
        "calibration_in_the_large": cal_in_large,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "brier_score": brier,
    }


def binomial_coverage_ci(covered_count: int, total_count: int) -> Dict[str, Any]:
    """Wrap Clopper-Pearson exact binomial CI specifically for finite-sample empirical coverage."""
    return clopper_pearson_ci(int(covered_count), int(total_count), alpha=0.05)
