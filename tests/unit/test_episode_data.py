"""Unit tests for V2 episode provenance, validation, and replay diagnostics."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from training.data import EpisodeDataset, EpisodeRecord, PartitionSpec, TrajectorySplitManager
from training.data import validate_episode_datasets
from training.replay.prioritized_replay import PrioritizedSequenceReplayBuffer
from training.replay.sequence_sampler import slice_episode_into_segments


@pytest.fixture
def record() -> EpisodeRecord:
    obs = np.zeros((2, 82))
    obs[:, 42] = obs[:, 58] = 1.0
    return EpisodeRecord(
        trajectory_id="trajectory-a",
        split_name="train",
        regime="ou_drift",
        seed=1000,
        obs=obs,
        actions=np.array([1, 3]),
        rewards=np.array([0.5, 0.75]),
        dones=np.array([0.0, 1.0]),
        target_gains=np.zeros((2, 9)),
        optimal_actions=np.array([3, 3]),
        h_states=np.ones((2, 64)),
        c_states=np.zeros((2, 64)),
        posterior_means=np.zeros((2, 21)),
        posterior_vars=np.ones((2, 21)),
        true_theta_z=np.zeros((2, 21)),
        decoded_failures=np.zeros(2, dtype=int),
        static_failures=np.zeros(2, dtype=int),
    )


def test_dataset_rejects_duplicate_and_foreign_episodes(record) -> None:
    train = EpisodeDataset("train")
    train.add(record)
    with pytest.raises(ValueError, match="Duplicate trajectory_id"):
        train.add(record)
    with pytest.raises(ValueError, match="Cannot insert split 'test'"):
        train.add(replace(record, trajectory_id="other", split_name="test"))
    train.trajectory_ids.clear()
    assert train.trajectory_ids == {"trajectory-a"}
    assert len(train) == 1


def test_dataset_validation_detects_leakage_between_evaluation_splits(record) -> None:
    datasets = [EpisodeDataset(name) for name in ("train", "val", "test")]
    for dataset in datasets:
        dataset.add(replace(record, split_name=dataset.split_name, trajectory_id=dataset.split_name))
    validate_episode_datasets(datasets)

    datasets[-1].add(replace(record, split_name="test", trajectory_id="val"))
    with pytest.raises(ValueError, match="Trajectory leakage.*val"):
        validate_episode_datasets(datasets)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("empty", "split 'train' is empty"),
        ("shape", "invalid obs shape"),
        ("histogram", "Z syndrome histogram sum"),
        ("reward", "non-finite rewards"),
    ],
)
def test_dataset_validator_checks_episode_integrity(record, defect, message) -> None:
    train = EpisodeDataset("train")
    if defect == "shape":
        record.obs = record.obs[:, :8]
    elif defect == "histogram":
        record.obs[-1, 58] = 0.5  # The final epoch must be validated too.
    elif defect == "reward":
        record.rewards[-1] = np.nan
    if defect != "empty":
        train.add(record)
    with pytest.raises(ValueError, match=message):
        validate_episode_datasets([train])


def test_partition_seed_endpoints_and_regime_seeds_are_distinct() -> None:
    manager = TrajectorySplitManager()
    first = manager.episode_seed("test", 2026, 0)
    last = manager.episode_seed("test", 2099, 0)
    other_regime = manager.episode_seed("test", 2026, 1)
    assert len({first, last, other_regime}) == 3
    assert manager.episode_seed("test", 2026, 0) == first
    for seed in (2025, 2100):
        with pytest.raises(ValueError, match="outside 'test' partition range"):
            manager.episode_seed("test", seed, 0)


def test_partition_ranges_sharing_an_endpoint_overlap() -> None:
    with pytest.raises(ValueError, match="Trajectory seed overlap"):
        TrajectorySplitManager({
            "train": PartitionSpec("train", (1, 2), ("ou_drift",)),
            "val": PartitionSpec("val", (2, 3), ("ou_drift",)),
        })


def test_replay_preserves_trajectory_and_tracks_live_and_sampled_regimes(record) -> None:
    segment, = slice_episode_into_segments(
        obs=record.obs, actions=record.actions, rewards=record.rewards, dones=record.dones,
        target_gains=record.target_gains, optimal_actions=record.optimal_actions,
        h_states=record.h_states, c_states=record.c_states,
        burn_in_steps=1, unroll_steps=1, n_step_td=2,
        family=record.regime, seed=record.seed, trajectory_id=record.trajectory_id,
    )
    assert (segment.trajectory_id, segment.family, segment.seed) == ("trajectory-a", "ou_drift", 1000)
    np.testing.assert_array_equal(segment.rewards, [0.5, 0.75, 0.0, 0.0])
    np.testing.assert_array_equal(segment.dones, [0.0, 1.0, 1.0, 1.0])

    replay = PrioritizedSequenceReplayBuffer(capacity=2, seed=123)
    replay.add(segment)
    replay.add(replace(segment, family="zz_crosstalk", trajectory_id="trajectory-b"))
    assert replay.sampled_regime_diagnostics() == {}
    first_batch, _, _ = replay.sample(batch_size=2)
    assert replay.sampled_regime_diagnostics() == {"ou_drift": 1, "zz_crosstalk": 1}

    replay.add(replace(segment, family="zz_crosstalk", trajectory_id="trajectory-c"))
    assert replay.regime_distribution() == {"zz_crosstalk": 2}
    second_batch, _, _ = replay.sample(batch_size=3)
    assert len(second_batch) == 3
    assert {seg.trajectory_id for seg in second_batch} <= {"trajectory-b", "trajectory-c"}
    expected = Counter(seg.family for seg in first_batch + second_batch)
    assert replay.sampled_regime_diagnostics() == expected
    replay.sampled_regime_diagnostics().clear()
    assert replay.sampled_regime_diagnostics() == expected


def test_evaluation_aggregates_regime_metrics_without_cross_episode_switches(
    monkeypatch, record
) -> None:
    from training.evaluation import evaluate_policy as evaluation
    from training.rewards.reward_diagnostics import REWARD_TERM_KEYS

    def generate_episode(*, family, seed, split_name, num_epochs, **kwargs):
        assert num_epochs == 2
        is_drift = family == "ou_drift"
        reward = {term: 0.0 for term in REWARD_TERM_KEYS}
        reward["reward/total_reward"] = 1.0 if is_drift else -0.5
        return replace(
            record,
            trajectory_id=f"{family}-{seed}",
            split_name=split_name,
            regime=family,
            actions=np.array([1, 3] if is_drift else [0, 0]),
            optimal_actions=np.array([1, 1] if is_drift else [0, 0]),
            decoded_failures=np.array([0, 1] if is_drift else [2, 2]),
            static_failures=np.array([2, 3]),
            true_theta_z=np.full((2, 21), 0.02),
            reward_terms=[reward, reward],
        )

    monkeypatch.setattr(evaluation, "generate_v2_qec_episode", generate_episode)
    result = evaluation.evaluate_policy_on_split(
        net=None, regimes=["ou_drift", "zz_crosstalk"], seed_start=2026, seed_end=2026,
        split_name="test", num_epochs=2, window_rounds=10,
    )

    assert result["total_rounds"] == 40
    assert result["mean_ler"] == pytest.approx(5 / 40)
    assert result["static_ler"] == pytest.approx(10 / 40)
    assert result["ler_reduction_pct"] == pytest.approx(50)
    assert result["per_regime_ler"] == pytest.approx({"ou_drift": 0.05, "zz_crosstalk": 0.20})
    assert result["worst_regime"] == "zz_crosstalk"
    assert result["worst_regime_reward"] == -0.5
    assert result["mean_step_reward"] == 0.25
    assert result["action_switch_rate"] == 0.5
    assert result["oracle_action_agreement"] == 0.75
    assert result["action_histogram"] == [2, 1, 0, 1, 0, 0]
    assert result["posterior_21_rmse"] == pytest.approx(0.02)
