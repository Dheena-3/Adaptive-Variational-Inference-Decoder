"""Category 04: Bridge 4 — Auditable Calibration Module to Weight Projection (`04_calibration`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from common.paths import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from layer3.inference.calibration import (
    CalibrationEngine,
    project_calibrated_candidate_weights,
)
from simulation.stimulus.canonical_stream import generate_canonical_stimulus


@pytest.mark.contract
def test_calibration_isolation_timeout_and_stale_rejection() -> None:
    bundle = generate_canonical_stimulus("cal_split_01", seed=401, num_rounds=512, noise_family="hot_pair")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)

    eng = CalibrationEngine(
        forbidden_train_trial_ids=["train_01"],
        forbidden_eval_trial_ids=["eval_heldout_01"],
    )
    # Leakage rejection
    r_train = eng.calibrate(sx, sz, source_trial_ids=["train_01"], shot_budget=256)
    assert r_train.status == "rejected"
    r_eval = eng.calibrate(sx, sz, source_trial_ids=["eval_heldout_01"], shot_budget=256)
    assert r_eval.status == "rejected"

    # Timeout rejection (S05)
    r_to = eng.calibrate(sx, sz, source_trial_ids=["cal_split_01"], shot_budget=256, timeout_ms=5.0, forced_elapsed_ms=25.0)
    assert r_to.status == "failed"
    proj_to = project_calibrated_candidate_weights(r_to)
    assert proj_to["accepted"] is False and proj_to["posterior_used"] is False

    # Valid calibration + stale check (S06)
    r_ok = eng.calibrate(sx, sz, source_trial_ids=["cal_split_01"], shot_budget=256, epoch_id=1)
    assert r_ok.status == "success" and r_ok.shot_count == 256
    proj_stale = project_calibrated_candidate_weights(r_ok, current_epoch=50, max_staleness_epochs=16)
    assert proj_stale["accepted"] is False and proj_stale["reason"] == "stale_calibration"


@pytest.mark.integration
@pytest.mark.publication
def test_calibration_budget_sweep_and_weight_projection_traceability() -> None:
    cal_bundle = generate_canonical_stimulus("cal_sweep_01", seed=402, num_rounds=1024, noise_family="hot_pair", correlation_strength=0.10)
    sx = np.array([e.s_x for e in cal_bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in cal_bundle.events], dtype=np.uint8)

    eng = CalibrationEngine()
    rec_off = eng.calibrate(sx, sz, source_trial_ids=["cal_sweep_01"], shot_budget=0, enabled=False)
    proj_off = project_calibrated_candidate_weights(rec_off)
    assert rec_off.status == "incomplete" and proj_off["accepted"] is False

    cv_by_budget = {}
    for budget in (64, 128, 256, 512, 1024):
        rec = eng.calibrate(sx, sz, source_trial_ids=["cal_sweep_01"], shot_budget=budget, enabled=True)
        assert rec.status == "success"
        assert rec.shot_count == budget
        proj = project_calibrated_candidate_weights(rec, pair_weight_scale=1.15)
        assert proj["accepted"] is True
        assert proj["calibration_id"] == rec.calibration_id
        assert proj["input_hash"] == rec.input_hash
        # Hot-pair calibration must shift Q7.8 weights away from uniform static bank (1128)
        assert not np.array_equal(proj["weights_q78"], proj_off["weights_q78"])
        cv_by_budget[budget] = float(rec.uncertainty["observable_cv_mean"])

    # Higher calibration shot budgets reduce observable relative posterior uncertainty (CV)
    assert cv_by_budget[1024] < cv_by_budget[64]


@pytest.mark.integration
def test_daemon_calibration_on_vs_off(
    daemon_bin: Path, live_bridge_socket: Path, tmp_path: Path, repo_root: Path
) -> None:
    m_off = tmp_path / "cal_off.json"
    m_on = tmp_path / "cal_on.json"
    for cal_shots, mode_flag, out_p in ((0, "off", m_off), (256, "on", m_on)):
        subprocess.run(
            [
                str(daemon_bin),
                "--backend",
                "sim",
                "--socket",
                str(live_bridge_socket),
                "--scenario",
                "correlated_pauli_events",
                "--controller-mode",
                "avid_r2d2",
                "--calibration-mode",
                mode_flag,
                "--calibration-shots",
                str(cal_shots),
                "--rounds",
                "512",
                "--window",
                "256",
                "--seed",
                "2026",
                "--metrics-out",
                str(out_p),
            ],
            cwd=str(repo_root),
            check=True,
            timeout=30,
        )
    rep_off = json.loads(m_off.read_text(encoding="utf-8"))
    rep_on = json.loads(m_on.read_text(encoding="utf-8"))
    assert rep_off["calibration"]["status"] == "off" and rep_off["calibration"]["shot_count"] == 0
    assert rep_on["calibration"]["status"] == "success" and rep_on["calibration"]["shot_count"] == 256
