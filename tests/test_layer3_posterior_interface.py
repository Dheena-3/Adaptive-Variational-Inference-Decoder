"""Layer 3 Bayesian Posterior & Identifiability Interface Tests (`test_layer3_posterior_interface.py`)."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from layer3.forward_model import (
    JointSyndromeForwardModel,
    ParameterTransitionPrior,
    exact_syndrome_probabilities,
)
from layer3.identifiability import (
    analyze_jacobian_svd,
    compute_syndrome_jacobian,
    project_identifiable_and_null_coordinates,
    sample_nullspace_perturbation,
)
from layer3.inference import (
    SequentialPosteriorEstimator,
    compute_posterior_predictive_checks,
    evaluate_uncertainty_calibration,
)
from layer3.inference.posterior_head import LogitLaplacePosteriorHead
from layer3.inference.temporal_encoder import TemporalSyndromeEncoder
from layer3.interfaces import PosteriorPacket, export_posterior_for_layer2


@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("readout", [0.0, 0.03])
def test_layer3_analytical_jacobian_vs_finite_differences_and_svd(basis, readout) -> None:
    rng = np.random.default_rng(3001)
    theta = rng.uniform(0.005, 0.045, size=21).astype(np.float64)
    J_ana = compute_syndrome_jacobian(theta, basis, readout)

    eps = 1e-6
    J_fd = np.zeros_like(J_ana)
    for m in range(21):
        tp = theta.copy()
        tm = theta.copy()
        tp[m] += eps
        tm[m] -= eps
        J_fd[:, m] = (
            exact_syndrome_probabilities(tp, basis, readout)
            - exact_syndrome_probabilities(tm, basis, readout)
        ) / (2.0 * eps)

    assert float(np.max(np.abs(J_ana - J_fd))) < 1e-9

    svd = analyze_jacobian_svd(theta, basis, readout)
    assert svd["rank"] == 9
    assert svd["nullity"] == 12
    np.testing.assert_allclose(J_ana @ svd["V_nullspace"], 0, atol=1e-12)
    basis_matrix = np.column_stack([svd["V_observable"], svd["V_nullspace"]])
    np.testing.assert_allclose(basis_matrix.T @ basis_matrix, np.eye(21), atol=1e-12)
    assert svd["parameter_observability_leverage"].sum() == pytest.approx(9)


def test_layer3_sequential_posterior_packet_export_and_calibration() -> None:
    rng = np.random.default_rng(3002)
    theta_z = np.full(21, 0.012, dtype=np.float64)
    theta_z[4] = 0.052
    theta_z[9 + 3] = 0.076  # ZZ pair (4, 5)
    theta_x = np.full(21, 0.006, dtype=np.float64)

    fwd = JointSyndromeForwardModel()
    _, _, sx, sz = fwd.sample_syndrome_window(rng, theta_z, theta_x, window_rounds=1024)

    est = SequentialPosteriorEstimator(temporal_beta=0.50)
    pkt = est.step_from_syndrome_windows(sx, sz)
    assert isinstance(pkt, PosteriorPacket)

    payload = export_posterior_for_layer2(pkt)
    assert payload["posterior_mean_21"].shape == (21,)
    assert payload["posterior_var_21"].shape == (21,)

    ppc = compute_posterior_predictive_checks(pkt.hist_x_16, pkt.posterior_mean_21, "X")
    assert ppc["tvd"] < 0.05

    cal = evaluate_uncertainty_calibration(theta_z, pkt.posterior_mean_21, pkt.posterior_var_21, "X")
    assert cal["identifiable_orbit_9_rmse"] < 0.03
    assert cal["uncertainty_null_to_obs_ratio"] > 1.2

    proj = project_identifiable_and_null_coordinates(theta_z)
    assert proj["psi_observable"].shape == (9,)
    assert proj["psi_nullspace"].shape == (12,)

    theta_null = sample_nullspace_perturbation(theta_z, rng=rng, scale=0.01)
    assert theta_null.shape == (21,)


def test_layer3_symmetric_dual_basis_x_and_z_estimation() -> None:
    rng = np.random.default_rng(3003)
    theta_z = np.full(21, 0.010, dtype=np.float64)
    theta_z[4] = 0.048
    theta_z[9 + 3] = 0.080
    theta_x = np.full(21, 0.009, dtype=np.float64)
    theta_x[2] = 0.055
    theta_x[9 + 8] = 0.075  # vertical X-pair (1, 4)

    fwd = JointSyndromeForwardModel()
    _, _, sx, sz = fwd.sample_syndrome_window(rng, theta_z, theta_x, window_rounds=1024)

    est = SequentialPosteriorEstimator(temporal_beta=0.50, infer_x_faults=True)
    pkt = est.step_from_syndrome_windows(sx, sz)
    assert pkt.posterior_mean_x_21 is not None
    assert pkt.posterior_var_x_21 is not None
    assert pkt.posterior_mean_x_21.shape == (21,)
    assert pkt.estimator_residual_tvd < 0.05
    assert pkt.estimator_residual_tvd_z < 0.05
    payload = pkt.to_layer2_dict()
    assert "posterior_mean_x_21" in payload
    assert "posterior_var_x_21" in payload


@pytest.mark.parametrize("basis, signatures", [("X", (1, 3, 2)), ("Z", (1, 1, 0))])
@pytest.mark.parametrize("readout", [0.0, 0.07])
def test_syndrome_likelihood_matches_sparse_fault_enumeration(basis, signatures, readout):
    # Qubits 0 and 1, plus their coupler. The coupler is invisible to Z checks.
    theta = np.zeros(21)
    rates = (0.10, 0.20, 0.30)
    theta[[0, 1, 9]] = rates
    expected = np.zeros(16)
    for events in product((0, 1), repeat=3):
        syndrome, event_mass = 0, 1.0
        for active, rate, signature in zip(events, rates, signatures):
            if active:
                syndrome ^= signature
            event_mass *= rate if active else 1.0 - rate
        for mask in range(16):
            flipped = mask.bit_count()
            expected[syndrome ^ mask] += (
                event_mass * readout**flipped * (1.0 - readout)**(4 - flipped)
            )
    actual = exact_syndrome_probabilities(theta, basis, readout)
    assert np.all(actual >= 0)
    assert actual.sum() == pytest.approx(1.0)
    # Each impossible bin adds at most 1e-12 before the model renormalizes.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=16e-12)


def test_transition_prior_restores_anchor_and_caps_propagated_uncertainty():
    prior = ParameterTransitionPrior(
        ar_persistence=0.5, process_logit_std=0.25, stationary_logit_std=0.5,
    )
    anchor, stationary_var = prior.predict_prior()
    previous_var = np.full(21, 0.5)
    previous_var[-1] = 10.0
    predicted, predicted_var = prior.predict_prior(anchor + 2.0, previous_var)
    np.testing.assert_allclose(predicted, anchor + 1.0)
    np.testing.assert_allclose(predicted_var[:-1], 0.1875)
    assert predicted_var[-1] == pytest.approx(0.3375)
    reset_mean, reset_var = prior.predict_prior(predicted, predicted_var, reset_prior=True)
    np.testing.assert_array_equal(reset_mean, anchor)
    np.testing.assert_array_equal(reset_var, stationary_var)


def test_temporal_encoder_keeps_missing_basis_history_and_flushes_on_recalibration():
    zero, one, two = np.eye(16)[:3]
    encoder = TemporalSyndromeEncoder(temporal_beta=0.25)
    encoder.update(zero, one, 20, 12)
    filtered = encoder.update(two, zero, 8, 0)
    np.testing.assert_allclose(filtered["filtered_hist_x"], 0.25 * zero + 0.75 * two)
    np.testing.assert_array_equal(filtered["filtered_hist_z"], one)
    assert filtered["effective_rounds_x"] == 13
    assert filtered["effective_rounds_z"] == 3

    filtered["filtered_hist_z"][:] = 0
    following = encoder.update(two, zero, 8, 0)
    np.testing.assert_array_equal(following["filtered_hist_z"], one)
    reset = encoder.update(one, two, 4, 6, recalibrate=True)
    np.testing.assert_array_equal(reset["filtered_hist_x"], one)
    np.testing.assert_array_equal(reset["filtered_hist_z"], two)
    assert (reset["effective_rounds_x"], reset["effective_rounds_z"]) == (4, 6)


def test_posterior_head_without_observations_retains_logit_prior():
    mean, variance = ParameterTransitionPrior().predict_prior()
    posterior = LogitLaplacePosteriorHead().infer_posterior(
        np.eye(16)[15], 0, mean, variance, basis_checks="Z",
    )
    np.testing.assert_array_equal(posterior["posterior_mean_logit_21"], mean)
    np.testing.assert_allclose(posterior["posterior_cov_logit_21x21"], np.diag(variance))
    assert np.all(posterior["posterior_var_21"] > 0)


def test_estimator_filters_masked_syndromes_and_omits_disabled_basis():
    estimator = SequentialPosteriorEstimator()
    packet = estimator.step_from_syndrome_windows(
        syndromes_x=np.array([[1, 0, 0, 1], [1, 1, 1, 1], [0, 1, 0, 0]]),
        syndromes_z=np.array([4, 7, 5]),
        validity_mask_x=np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1]]),
        validity_mask_z=np.zeros(3),
    )
    np.testing.assert_array_equal(packet.hist_x_16, (np.eye(16)[9] + np.eye(16)[2]) / 2)
    np.testing.assert_array_equal(packet.hist_z_16, np.eye(16)[0])
    assert (packet.valid_rounds_x, packet.valid_rounds_z) == (2, 0)
    assert packet.posterior_mean_x_21 is None
    assert packet.posterior_var_x_21 is None
    payload = export_posterior_for_layer2(packet)
    assert {"posterior_mean_x_21", "posterior_var_x_21", "estimator_residual_tvd_z"}.isdisjoint(payload)


def test_dual_basis_uses_independent_histories_and_recalibrates_both():
    hx = np.eye(16)[0]
    hz_calm = 0.96 * hx + 0.04 * np.eye(16)[9]
    hz_burst = 0.70 * hx + 0.30 * np.eye(16)[9]
    estimator = SequentialPosteriorEstimator(infer_x_faults=True)
    control = SequentialPosteriorEstimator(infer_x_faults=True)
    estimator.step_from_histograms(hx, hz_burst, 256, 256)
    control.step_from_histograms(hx, hz_calm, 256, 256)
    second = estimator.step_from_histograms(hx, hz_calm, 256, 256)
    clean_history = control.step_from_histograms(hx, hz_calm, 256, 256)
    np.testing.assert_allclose(second.posterior_mean_21, clean_history.posterior_mean_21)
    np.testing.assert_allclose(second.posterior_var_21, clean_history.posterior_var_21)
    assert not np.allclose(second.posterior_mean_x_21, clean_history.posterior_mean_x_21)

    recalibrated = estimator.step_from_histograms(hx, hz_calm, 256, 256, recalibrate=True)
    fresh = SequentialPosteriorEstimator(infer_x_faults=True).step_from_histograms(
        hx, hz_calm, 256, 256,
    )
    assert recalibrated.epoch_id == 2
    for field in (
        "posterior_mean_21", "posterior_var_21", "posterior_mean_x_21", "posterior_var_x_21",
    ):
        np.testing.assert_allclose(getattr(recalibrated, field), getattr(fresh, field))

    estimator.reset()
    restarted = estimator.step_from_histograms(hx, hz_calm, 256, 256)
    assert restarted.epoch_id == 0
    assert restarted.posterior_innovation_l2 == 0.0
    np.testing.assert_allclose(restarted.posterior_mean_x_21, fresh.posterior_mean_x_21)


@pytest.fixture
def posterior_packet():
    hist = np.eye(16)[0]
    return PosteriorPacket(
        epoch_id=4, posterior_mean_21=np.full(21, 0.01), posterior_var_21=np.zeros(21),
        hist_x_16=hist.copy(), hist_z_16=hist.copy(), valid_rounds_x=64, valid_rounds_z=32,
        estimator_residual_tvd=0.0, posterior_mean_x_21=np.full(21, 0.02),
        posterior_var_x_21=np.full(21, 0.001), diagnostics={"simulation_truth": 123},
    )


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("posterior_mean_21", np.zeros((1, 21)), "shape"),
        ("posterior_var_21", np.zeros(20), "shape"),
        ("hist_x_16", np.zeros(15), "shape"),
        ("hist_z_16", np.zeros(17), "shape"),
        ("posterior_mean_21", np.full(21, np.nan), "finite"),
        ("posterior_var_21", np.full(21, np.inf), "finite"),
        ("posterior_var_21", np.full(21, -0.01), "non-negative"),
    ],
)
def test_posterior_packet_rejects_invalid_payloads(posterior_packet, field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(posterior_packet, **{field: value})


def test_layer2_export_excludes_diagnostics_and_copies_arrays(posterior_packet):
    payload = export_posterior_for_layer2(posterior_packet)
    assert "diagnostics" not in payload
    assert "simulation_truth" not in payload
    assert payload["epoch_id"] == 4
    assert payload["estimator_residual_tvd_z"] == 0.0
    for field in (
        "posterior_mean_21", "posterior_var_21", "posterior_mean_x_21", "posterior_var_x_21",
        "hist_x_16", "hist_z_16", "observability_leverage_21",
    ):
        original = getattr(posterior_packet, field)
        before = original.copy()
        np.testing.assert_array_equal(payload[field], before)
        payload[field][:] = 1
        np.testing.assert_array_equal(original, before)
    with pytest.raises(TypeError, match="Expected PosteriorPacket"):
        export_posterior_for_layer2(payload)

