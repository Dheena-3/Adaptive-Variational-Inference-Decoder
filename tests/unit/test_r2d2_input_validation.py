"""Unit tests for R2D2 inference input validation across checkpoint versions."""

import numpy as np
import pytest

from training.models.r2d2_network import R2D2Network


@pytest.mark.parametrize(("input_dim", "other_dim"), [(8, 82), (82, 8)])
def test_network_rejects_other_versions_observation_width(input_dim, other_dim) -> None:
    net = R2D2Network(input_dim=input_dim, seed=123)
    h, c = net.zero_state()

    with pytest.raises(ValueError, match="expected observation shape"):
        net.step(np.zeros(other_dim), h, c)
    with pytest.raises(ValueError, match="expected shape"):
        net.forward_sequence(np.zeros((2, other_dim)))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_network_rejects_nonfinite_observation_at_any_epoch(value) -> None:
    net = R2D2Network(seed=123)
    h, c = net.zero_state()
    obs = np.zeros((2, 82))
    obs[-1, -1] = value

    with pytest.raises(ValueError, match="NaN/Inf observation"):
        net.step(obs[-1], h, c)
    with pytest.raises(ValueError, match="NaN/Inf sequence"):
        net.forward_sequence(obs)
