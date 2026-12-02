"""Category 01: Bridge 1 — Noise Generator to Canonical Stimulus Stream (`01_stimulus_and_noise`)."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

from common.paths import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulation.stimulus.canonical_stream import (
    export_stimulus_bundle,
    generate_canonical_stimulus,
    replay_stimulus_binary,
)
from training.data.trajectory_split import TrajectorySplitManager


@pytest.mark.contract
def test_stimulus_determinism_and_binary_hash_equality(tmp_path: Path) -> None:
    b1 = generate_canonical_stimulus("det_t1", seed=4242, num_rounds=512, noise_family="hot_pair")
    b2 = generate_canonical_stimulus("det_t1", seed=4242, num_rounds=512, noise_family="hot_pair")
    b_diff = generate_canonical_stimulus("det_t1", seed=4243, num_rounds=512, noise_family="hot_pair")

    assert b1.binary_sha256 == b2.binary_sha256
    assert b1.container_bytes == b2.container_bytes
    assert b1.binary_sha256 != b_diff.binary_sha256

    paths = export_stimulus_bundle(b1, tmp_path)
    replayed = replay_stimulus_binary(paths["bin"])
    assert replayed["binary_sha256"] == b1.binary_sha256
    assert replayed["num_packets"] == 512
    assert [p.seq_id for p in replayed["packets"]] == list(range(512))


@pytest.mark.integration
def test_nonstationary_transition_spatial_correlation_and_noisy_readout() -> None:
    # Non-stationary abrupt transition raises syndrome density inside burst segment [0.40, 0.70)
    abrupt = generate_canonical_stimulus("abrupt_t1", seed=777, num_rounds=2000, noise_family="abrupt_switch", correlation_strength=0.10)
    sx = np.array([e.s_x for e in abrupt.events])
    pre_rate = float(np.mean(sx[:750] != 0))
    burst_rate = float(np.mean(sx[850:1350] != 0))
    post_rate = float(np.mean(sx[1450:] != 0))
    assert burst_rate > pre_rate + 0.08
    assert burst_rate > post_rate + 0.08

    # Hot pair (4,5) triggers X checks 1 & 2 simultaneously -> co-activation s_x == 0x6 vs calm stationary
    hp = generate_canonical_stimulus("hp_t1", seed=888, num_rounds=4000, noise_family="hot_pair", correlation_strength=0.12, readout_flip_prob=0.0)
    calm = generate_canonical_stimulus("calm_t1", seed=888, num_rounds=4000, noise_family="stationary", readout_flip_prob=0.0)
    hp_co = float(np.mean(np.array([e.s_x for e in hp.events]) == 0x6))
    calm_co = float(np.mean(np.array([e.s_x for e in calm.events]) == 0x6))
    assert hp_co > calm_co * 3.0

    # Noisy readout alters syndromes independently of data errors
    ro_noisy = generate_canonical_stimulus("ro_t1", seed=999, num_rounds=1000, noise_family="stationary", readout_flip_prob=0.08)
    ro_clean = generate_canonical_stimulus("ro_t2", seed=999, num_rounds=1000, noise_family="stationary", readout_flip_prob=0.0)
    assert any(t.readout_flip_x != 0 or t.readout_flip_z != 0 for t in ro_noisy.truth)
    assert all(t.readout_flip_x == 0 and t.readout_flip_z == 0 for t in ro_clean.truth)


@pytest.mark.contract
def test_train_calibration_test_split_isolation() -> None:
    mgr = TrajectorySplitManager()
    mgr.verify_disjoint_seed_ranges()
    lo_t, hi_t = mgr.partitions["train"].seed_range
    lo_v, hi_v = mgr.partitions["val"].seed_range
    lo_e, hi_e = mgr.partitions["test"].seed_range
    lo_h, hi_h = mgr.partitions["heldout_mixtures"].seed_range
    train_ids = set(range(lo_t, hi_t + 1))
    cal_ids = set(range(lo_v, hi_v + 1))
    test_ids = set(range(lo_e, hi_e + 1))
    held_ids = set(range(lo_h, hi_h + 1))
    assert train_ids.isdisjoint(cal_ids)
    assert train_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(held_ids)
    assert cal_ids.isdisjoint(test_ids)
