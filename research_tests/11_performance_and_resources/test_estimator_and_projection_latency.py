"""Performance Breakdown: Estimator & Q7.8 Weight Projection Latencies (`11_performance_and_resources`)."""

from __future__ import annotations

import time
import numpy as np
import pytest

from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
from simulation.stimulus.canonical_stream import generate_canonical_stimulus
from training.environments.decoder_in_loop import project_q78_weights_d3


@pytest.mark.integration
def test_estimator_and_weight_projection_percentiles() -> None:
    """Independently measure slow-path Bayesian estimator and weight projection latencies."""
    bundle = generate_canonical_stimulus("perf_est_proj", seed=1102, num_rounds=2048, noise_family="gradual_drift")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)

    est = SequentialPosteriorEstimator(temporal_beta=0.55)
    est_ms = []
    proj_us = []
    for ep in range(8):
        s_ep = sx[ep * 256 : (ep + 1) * 256]
        z_ep = sz[ep * 256 : (ep + 1) * 256]
        t0 = time.perf_counter()
        pkt = est.step_from_syndrome_windows(s_ep, z_ep)
        est_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        w_q = project_q78_weights_d3(pkt.posterior_mean_21[:9], pkt.posterior_mean_21[9:], pair_weight_scale=1.15)
        proj_us.append((time.perf_counter() - t1) * 1e6)
        assert w_q.shape == (9,)

    assert float(np.median(est_ms)) < 250.0
    assert float(np.max(est_ms)) < 1000.0
    assert float(np.median(proj_us)) < 5000.0
