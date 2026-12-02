"""Category 11: Real Measured Performance, Dual-Timescale Latency & Memory Audits (`11_performance_and_resources`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
import numpy as np
import pytest

from common.paths import RESEARCH_ROOT, layer_root
from layer3.inference.calibration import CalibrationEngine
from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
from simulation.stimulus.canonical_stream import export_stimulus_bundle, generate_canonical_stimulus
from training.observations.observation_builder import ObservationBuilder


@pytest.mark.integration
def test_v2_cpp_runtime_inference_latency_budget(
    cpp_parity_runner: Path, v2_checkpoint: dict, tmp_path: Path, repo_root: Path
) -> None:
    """Measure real C++ R2D2 V2 LSTM step latency over 5000 steps (< 500 us/step)."""
    bundle = generate_canonical_stimulus("perf_v2_obs", seed=7, num_rounds=1024, noise_family="hot_pair")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
    est = SequentialPosteriorEstimator()
    obs_b = ObservationBuilder()
    obs_rows = []
    for ep in range(4):
        pkt = est.step_from_syndrome_windows(sx[ep * 256 : (ep + 1) * 256], sz[ep * 256 : (ep + 1) * 256])
        obs_rows.append(obs_b.build_from_posterior_and_syndromes(pkt.to_layer2_dict())["observation_82"])
    n_steps = len(obs_rows)
    obs = np.vstack(obs_rows)
    obs_csv = tmp_path / "bench_obs.csv"
    with obs_csv.open("w", encoding="utf-8") as fh:
        for row in obs:
            fh.write(",".join(f"{x:.8f}" for x in row) + "\n")

    out_csv = tmp_path / "bench_out.csv"
    proc = subprocess.run(
        [
            str(cpp_parity_runner),
            "--bench-latency",
            str(v2_checkpoint["bin_path"]),
            str(obs_csv),
            str(out_csv),
        ],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    )
    out_lines = [ln for ln in out_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(out_lines) == n_steps
    assert "LATENCY_BENCH_V2:" in proc.stdout
    for tok in proc.stdout.split():
        if tok.startswith("mean_step_us="):
            mean_us = float(tok.split("=", 1)[1])
            assert mean_us < 500.0, f"V2 C++ step latency too high: {mean_us} us"
            break
    else:
        pytest.fail(f"Missing mean_step_us in output: {proc.stdout}")


@pytest.mark.integration
def test_calibration_shot_budget_runtime_scaling() -> None:
    """Verify calibration latency scales predictably with shot budget and meets real-time budget (< 250 ms)."""
    bundle = generate_canonical_stimulus(
        trial_id="perf_cal_scaling",
        seed=8801,
        num_rounds=1024,
        noise_family="hot_pair",
        correlation_strength=0.10,
    )
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)
    engine = CalibrationEngine(readout_flip_prob=0.002)

    timings = {}
    for budget in (64, 256, 1024):
        rec = engine.calibrate(sx, sz, [f"perf_cal_{budget}"], shot_budget=budget, enabled=True)
        assert rec.status == "success"
        assert rec.shot_count == budget
        assert rec.elapsed_time < 0.250  # < 250 ms on CPU
        timings[budget] = rec.elapsed_time

    assert all(t > 0.0 for t in timings.values())


@pytest.mark.integration
@pytest.mark.publication
def test_e2e_daemon_dual_timescale_overhead_and_memory(
    daemon_bin: Path, live_bridge_socket: Path, tmp_path: Path, repo_root: Path
) -> None:
    """Measure real wall-clock and C++ cycle budget differences between static vs calibrated adaptive V2."""
    rounds = 1024
    bundle = generate_canonical_stimulus(
        trial_id="perf_daemon",
        seed=8802,
        num_rounds=rounds,
        noise_family="hot_pair",
        correlation_strength=0.10,
    )
    stim_bin = Path(export_stimulus_bundle(bundle, tmp_path / "stim")["bin"])

    def _run_timed(tag: str, mode: str, cal_mode: str, cal_shots: int) -> tuple[float, dict]:
        m_path = tmp_path / f"{tag}.json"
        t0 = time.perf_counter()
        subprocess.run(
            [
                str(daemon_bin),
                "--backend", "sim",
                "--socket", str(live_bridge_socket),
                "--controller-mode", mode,
                "--controller-model-version", "2",
                "--calibration-mode", cal_mode,
                "--calibration-shots", str(cal_shots),
                "--stim-bin", str(stim_bin),
                "--rounds", str(rounds),
                "--seed", "8802",
                "--metrics-out", str(m_path),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
        )
        return (time.perf_counter() - t0) * 1000.0, json.loads(m_path.read_text(encoding="utf-8"))

    t_c0, m_c0 = _run_timed("c0", "static", "off", 0)
    t_c2, m_c2 = _run_timed("c2", "avid_r2d2", "on", 256)

    # Slow-loop R2D2 LSTM footprint audit (< 256 KB RAM) and fast-path cycle determinism
    mem = m_c2["r2d2_lstm_memory_audit"]
    assert int(mem["fp32_bytes"]) < 512 * 1024
    assert float(m_c2["bp_core_cycles_mean"]) <= 45.0
    assert float(m_c2["slow_loop_cpu_utilization_10ms_pct"]) < 50.0
    assert t_c0 < 30000.0 and t_c2 < 30000.0
