"""Category 14 Failure Injection: Stale, Unphysical & Corrupt Update Rejection (`14_failure_injection`)."""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import subprocess
import pytest

from layer3.inference.calibration import (
    CalibrationEngine,
    project_calibrated_candidate_weights,
)
from simulation.stimulus.canonical_stream import generate_canonical_stimulus


@pytest.mark.integration
def test_stale_and_unphysical_update_rejection_and_safe_fallback(
    daemon_bin: Path, live_bridge_socket: Path, tmp_path: Path, repo_root: Path
) -> None:
    """Stale calibration and corrupted estimator state both trigger safe fallback without crash."""
    bundle = generate_canonical_stimulus("fi_stale", seed=1404, num_rounds=256, noise_family="hot_pair")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
    cal = CalibrationEngine().calibrate(sx, sz, ["fi_stale"], shot_budget=256, epoch_id=0)
    assert cal.status == "success"

    proj_stale = project_calibrated_candidate_weights(cal, current_epoch=40, max_staleness_epochs=8)
    assert proj_stale["accepted"] is False
    assert proj_stale["reason"] == "stale_calibration"
    assert proj_stale["posterior_used"] is False

    # Daemon corrupted-epoch fallback safety injection must record fallback event safely
    m_out = tmp_path / "fi_fallback.json"
    subprocess.run(
        [
            str(daemon_bin),
            "--backend", "sim",
            "--socket", str(live_bridge_socket),
            "--scenario", "fallback_safety_trigger",
            "--controller-mode", "avid_r2d2",
            "--controller-model-version", "2",
            "--rounds", "1024",
            "--window", "256",
            "--seed", "1405",
            "--metrics-out", str(m_out),
        ],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
    )
    dm = json.loads(m_out.read_text(encoding="utf-8"))
    assert int(dm["fallback_events"]) >= 1
    assert dm["epoch_commit_reconciled"] is True
