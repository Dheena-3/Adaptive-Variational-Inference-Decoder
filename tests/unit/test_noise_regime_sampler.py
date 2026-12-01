"""Deterministic tests for burst transitions and held out noise mixtures."""

import numpy as np
import pytest

from training.environments.noise_regime_sampler import sample_physical_noise_trajectory


@pytest.mark.parametrize(("seed", "corrupted_epochs"), [(6, [8]), (7, [])])
def test_burst_and_recovery_flags_are_separate_from_readout_corruption(
    seed: int, corrupted_epochs: list[int]
) -> None:
    traj = sample_physical_noise_trajectory("nonstationary_burst", seed, num_epochs=13)
    np.testing.assert_array_equal(np.flatnonzero(traj["in_burst_seq"]), [4, 5, 10, 11])
    np.testing.assert_array_equal(np.flatnonzero(traj["post_burst_seq"]), [6, 12])
    np.testing.assert_array_equal(np.flatnonzero(traj["is_corrupted_seq"]), corrupted_epochs)
    np.testing.assert_array_equal(np.flatnonzero(traj["readout_flip_seq"]), corrupted_epochs)
    assert np.min(traj["theta_z_seq"][4, :9]) > np.max(traj["theta_z_seq"][6, :9])


@pytest.mark.parametrize(
    ("family", "canonical_regime", "readout", "streak"),
    [
        ("heldout_multi_pair_12_67", "zz_crosstalk", False, False),
        ("heldout_spatial_3qubit_streak", "zz_crosstalk", False, True),
        ("heldout_phenomenological_readout", "nonstationary_burst", True, False),
    ],
)
def test_heldout_mixtures_are_reproducible_and_keep_distinct_channels(
    family: str, canonical_regime: str, readout: bool, streak: bool
) -> None:
    traj = sample_physical_noise_trajectory(family, seed=3000, num_epochs=6)
    repeated = sample_physical_noise_trajectory(family, seed=3000, num_epochs=6)
    assert traj["canonical_regime"] == canonical_regime
    for key in ("theta_x_seq", "theta_z_seq"):
        theta = traj[key]
        assert theta.shape == (6, 21)
        assert np.all((theta > 0.0) & (theta < 0.5))
        np.testing.assert_array_equal(theta, repeated[key])

    np.testing.assert_array_equal(traj["readout_flip_seq"] > 0.0, np.full(6, readout))
    np.testing.assert_array_equal(traj["streak3_prob_seq"] > 0.0, np.full(6, streak))
