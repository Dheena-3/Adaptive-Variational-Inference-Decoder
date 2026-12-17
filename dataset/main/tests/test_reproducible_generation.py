"""Pure Layer-1 deterministic reproducibility and GCS fail-closed execution guard tests."""

from __future__ import annotations

import subprocess
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.avid_dq.collect_dataset import build_default_trajectory_plan
from simulation.stimulus.canonical_stream import generate_canonical_stimulus


def test_canonical_stimulus_seed_reproducibility() -> None:
    plan = build_default_trajectory_plan(num_rounds=256, trajectories_per_scenario=24, window_rounds=256)
    assert len(plan) == 96
    spec = plan[0]
    b1 = generate_canonical_stimulus(
        trial_id=spec.trajectory_id,
        seed=spec.seed,
        num_rounds=256,
        noise_family=spec.generator_family,
        correlation_strength=spec.correlation_strength,
        hot_pair_idx=spec.hot_pair_idx,
        readout_flip_prob=spec.readout_flip_prob,
        dropout_prob=spec.dropout_prob,
        epoch_size=256,
    )
    b2 = generate_canonical_stimulus(
        trial_id=spec.trajectory_id,
        seed=spec.seed,
        num_rounds=256,
        noise_family=spec.generator_family,
        correlation_strength=spec.correlation_strength,
        hot_pair_idx=spec.hot_pair_idx,
        readout_flip_prob=spec.readout_flip_prob,
        dropout_prob=spec.dropout_prob,
        epoch_size=256,
    )
    b_diff = generate_canonical_stimulus(
        trial_id=spec.trajectory_id,
        seed=spec.seed + 999,
        num_rounds=256,
        noise_family=spec.generator_family,
        correlation_strength=spec.correlation_strength,
        hot_pair_idx=spec.hot_pair_idx,
        readout_flip_prob=spec.readout_flip_prob,
        dropout_prob=spec.dropout_prob,
        epoch_size=256,
    )
    assert b1.binary_sha256 == b2.binary_sha256
    assert b1.binary_sha256 != b_diff.binary_sha256


def test_local_runner_fails_closed_for_full_execution() -> None:
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "run_avid_dq_local.sh")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Google Cloud Shell" in (proc.stderr + proc.stdout)
