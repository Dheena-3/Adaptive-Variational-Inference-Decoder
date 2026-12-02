"""Unit tests for V2 observation validation and temporal state."""

import numpy as np
import pytest

from training.observations.observation_builder import ObservationBuilder
from training.observations.observation_schema import (
    validate_observation_v2,
    variance_to_log_uncertainty,
)
from training.observations.syndrome_histogram import compute_basis_syndrome_stats


@pytest.fixture
def posterior_packet() -> dict:
    return {
        "posterior_mean_21": np.full(21, 0.02),
        "posterior_var_21": np.zeros(21),
        "hist_x_16": np.eye(16)[3],
        "hist_z_16": np.eye(16)[9],
    }


def test_all_dropped_rounds_use_neutral_histogram() -> None:
    bits = np.ones((3, 4), dtype=int)
    # Each round has one invalid check, even though the other checks are valid.
    mask = np.ones_like(bits)
    mask[:, 2] = 0
    stats = compute_basis_syndrome_stats(bits, mask)

    np.testing.assert_array_equal(stats["histogram"], np.eye(16)[0])
    assert stats["valid_rounds"] == 0
    assert stats["total_rounds"] == 3
    assert stats["all_dropped"] is True
    for metric in ("density", "adjacent_coactivation", "burst_subwindow_score"):
        assert stats[metric] == 0.0


def test_bit_rows_preserve_check_order_and_exclude_invalid_rounds() -> None:
    stats = compute_basis_syndrome_stats(
        np.array([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 1]]),
        np.array([1, 0, 1]),
    )
    np.testing.assert_array_equal(stats["histogram"], (np.eye(16)[3] + np.eye(16)[8]) / 2)
    assert stats["density"] == pytest.approx(3 / 8)
    assert stats["adjacent_coactivation"] == pytest.approx(1 / 6)


@pytest.mark.parametrize(
    ("syndromes", "mask", "message"),
    [
        ([], None, "at least 1 round"),
        ([16], None, "must lie in"),
        ([[0, 1]], None, "Unsupported syndrome array shape"),
        ([0, 1], [True], "Incompatible validity_mask shape"),
    ],
)
def test_invalid_syndrome_inputs(syndromes, mask, message) -> None:
    with pytest.raises(ValueError, match=message):
        compute_basis_syndrome_stats(np.asarray(syndromes), mask)


def test_temporal_features_saturate_and_reset(posterior_packet) -> None:
    builder = ObservationBuilder(max_config_age_epochs=2)
    posterior_packet["posterior_innovation_l2"] = 0.125
    first = builder.build_from_posterior_and_syndromes(posterior_packet)["telemetry_8"]
    assert first[4] == pytest.approx(0.125)
    assert first[7] == 0.0

    builder.record_action_update(config_changed=False)
    posterior_packet["posterior_mean_21"][0] = 0.12
    second = builder.build_from_posterior_and_syndromes(posterior_packet)["telemetry_8"]
    assert second[4] == pytest.approx(0.1)
    assert second[7] == 0.5

    for _ in range(2):
        builder.record_action_update(config_changed=False)
    saturated = builder.build_from_posterior_and_syndromes(posterior_packet)["telemetry_8"]
    assert saturated[4] == 0.0
    assert saturated[7] == 1.0

    builder.record_action_update(config_changed=True)
    changed = builder.build_from_posterior_and_syndromes(posterior_packet)["telemetry_8"]
    assert changed[4] == 0.0
    assert changed[7] == 0.0

    builder.record_action_update(config_changed=False)
    builder.reset()
    new_episode = builder.build_from_posterior_and_syndromes(posterior_packet)["telemetry_8"]
    assert new_episode[4] == pytest.approx(0.125)
    assert new_episode[7] == 0.0


@pytest.mark.parametrize(
    ("index", "value", "message"),
    [
        (20, 0.6, "Posterior means"),
        (41, -20.0, "Posterior log-variance"),
        (42, -0.01, "must be non-negative"),
        (45, 0.8, "X syndrome histogram sum"),
        (67, 0.8, "Z syndrome histogram sum"),
        (81, -0.1, "Telemetry"),
        (81, np.inf, "NaN or Inf"),
    ],
)
def test_observation_validator_rejects_invalid_blocks(posterior_packet, index, value, message) -> None:
    obs = ObservationBuilder().build_from_posterior_and_syndromes(posterior_packet)["observation_82"]
    validate_observation_v2(obs)  # Zero posterior variance is valid after log regularization.
    obs[index] = value
    with pytest.raises(ValueError, match=message):
        validate_observation_v2(obs)


@pytest.mark.parametrize("bad_variance", [-1e-9, np.nan, np.inf])
def test_log_uncertainty_rejects_invalid_variance(bad_variance: float) -> None:
    variances = np.zeros(21)
    variances[-1] = bad_variance
    with pytest.raises(ValueError, match="finite and non-negative"):
        variance_to_log_uncertainty(variances)
