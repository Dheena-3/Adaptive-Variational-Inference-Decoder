"""Category 03: Bridge 3 — Adaptive Estimation, Uncertainty & Stability (`03_adaptive_estimation`)."""

from __future__ import annotations

import sys
import numpy as np
import pytest

from common.paths import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from layer3.identifiability.svd_analysis import analyze_jacobian_svd
from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
from simulation.stimulus.canonical_stream import generate_canonical_stimulus
from suites.group_c_bayesian_sufficiency import finite_difference_syndrome_jacobian
from layer3.identifiability.sensitivity_jacobian import compute_syndrome_jacobian


@pytest.mark.contract
def test_jacobian_fd_identifiability_and_posterior_validity() -> None:
    rng = np.random.default_rng(303)
    th = rng.uniform(0.005, 0.06, size=21)
    J_exact = compute_syndrome_jacobian(th, basis_checks="X")
    J_fd = finite_difference_syndrome_jacobian(th, basis_checks="X", eps=1e-6)
    assert float(np.max(np.abs(J_exact - J_fd))) < 1e-8

    svd = analyze_jacobian_svd(th, basis_checks="X")
    assert svd["rank"] == 9
    assert svd["nullity"] == 12

    bundle = generate_canonical_stimulus("est_valid", seed=304, num_rounds=512, noise_family="hot_pair")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
    est = SequentialPosteriorEstimator()
    pkt = est.step_from_syndrome_windows(sx, sz)
    assert np.all(np.isfinite(pkt.posterior_mean_21)) and np.all(np.isfinite(pkt.posterior_var_21))
    assert np.all((pkt.posterior_mean_21 >= 0.0) & (pkt.posterior_mean_21 <= 0.49))
    assert np.all(pkt.posterior_var_21 >= 0.0)
    assert abs(float(np.sum(pkt.hist_x_16)) - 1.0) < 1e-6


@pytest.mark.integration
def test_abrupt_transition_tracking_and_invalid_posterior_rejection() -> None:
    bundle = generate_canonical_stimulus(
        "est_abrupt", seed=305, num_rounds=1536, noise_family="abrupt_switch", correlation_strength=0.10
    )
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)

    est = SequentialPosteriorEstimator()
    pair_est = []
    for ep in range(6):
        pkt = est.step_from_syndrome_windows(sx[ep * 256 : (ep + 1) * 256], sz[ep * 256 : (ep + 1) * 256], recalibrate=(ep == 3))
        pair_est.append(float(pkt.posterior_mean_21[9 + 3]))

    # Burst window raises estimated pair rate >= 3x relative to initial calm epoch
    assert max(pair_est[2:5]) > pair_est[0] * 3.0

    # Invalid NaN posterior is rejected by PosteriorPacket contract (S03/S04)
    from layer3.interfaces.posterior_packet import PosteriorPacket

    bad_mean = np.full(21, 0.012)
    bad_mean[4] = np.nan
    with pytest.raises(ValueError, match="finite"):
        PosteriorPacket(
            epoch_id=0,
            posterior_mean_21=bad_mean,
            posterior_var_21=np.full(21, 1e-4),
            hist_x_16=np.eye(16)[0],
            hist_z_16=np.eye(16)[0],
            valid_rounds_x=256,
            valid_rounds_z=256,
            estimator_residual_tvd=0.0,
        )
