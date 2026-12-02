"""Category 14 Failure Injection: Controller / Calibration Timeout Safe Fallback (`14_failure_injection`)."""

from __future__ import annotations

import numpy as np
import pytest

from layer3.inference.calibration import (
    CalibrationEngine,
    project_calibrated_candidate_weights,
)
from simulation.stimulus.canonical_stream import generate_canonical_stimulus


@pytest.mark.contract
def test_controller_calibration_timeout_triggers_explicit_failure_and_safe_fallback() -> None:
    """Exceeded calibration/slow-loop deadline emits status='failed' and falls back to static weights."""
    bundle = generate_canonical_stimulus("fi_timeout", seed=1406, num_rounds=256, noise_family="hot_pair")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)

    fallback_bank = np.full(9, 1128, dtype=np.int16)
    rec = CalibrationEngine().calibrate(
        sx, sz, ["fi_timeout"], shot_budget=256, timeout_ms=5.0, forced_elapsed_ms=25.0
    )
    assert rec.status == "failed"
    assert rec.reason == "calibration_timeout"

    proj = project_calibrated_candidate_weights(rec, fallback_weights_q78=fallback_bank)
    assert proj["accepted"] is False
    assert proj["posterior_used"] is False
    assert np.array_equal(proj["weights_q78"], fallback_bank)
