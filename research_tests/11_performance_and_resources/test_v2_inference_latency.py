"""Performance Breakdown: Layer 2 V2 LSTM Inference Latency (`11_performance_and_resources`)."""

from __future__ import annotations

import time
import numpy as np
import pytest

from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
from simulation.stimulus.canonical_stream import generate_canonical_stimulus
from training.export.export_checkpoint import load_r2d2_checkpoint_bin
from training.observations.observation_builder import ObservationBuilder


@pytest.mark.integration
def test_v2_python_inference_percentile_latency_distribution(v2_checkpoint: dict) -> None:
    """Measure median, P95, P99, and max per-step inference latency for V2 R2D2 LSTM."""
    net_v2, _ = load_r2d2_checkpoint_bin(v2_checkpoint["bin_path"], expected_version=2)
    bundle = generate_canonical_stimulus("perf_v2_dist", seed=1101, num_rounds=512, noise_family="hot_pair")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
    pkt = SequentialPosteriorEstimator().step_from_syndrome_windows(sx[:256], sz[:256])
    obs82 = ObservationBuilder().build_from_posterior_and_syndromes(pkt.to_layer2_dict())["observation_82"]

    h, c = net_v2.zero_state()
    lat_us = []
    for _ in range(200):
        t0 = time.perf_counter()
        st = net_v2.step(obs82, h, c)
        lat_us.append((time.perf_counter() - t0) * 1e6)
        h, c = st["h_next"], st["c_next"]

    arr = np.asarray(lat_us, dtype=np.float64)
    med, p95, p99, mx = [float(np.percentile(arr, q)) for q in (50, 95, 99, 100)]
    assert 0.0 < med < 5000.0
    assert p95 >= med and p99 >= p95 and mx >= p99
