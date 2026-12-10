"""Category 02: Bridge 2 — Layer 1 Observation Adapter to Layer 2 V2 Runtime Integration (`02_v2_runtime_integration`)."""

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

from layer3.inference.posterior_estimator import SequentialPosteriorEstimator
from simulation.stimulus.canonical_stream import generate_canonical_stimulus
from training.export.export_checkpoint import load_r2d2_checkpoint_bin
from training.observations.observation_builder import ObservationBuilder
from training.observations.observation_schema import validate_observation_v2


@pytest.mark.integration
def test_python_cpp_82d_parity_permutation_and_reset(
    v2_checkpoint: dict,
    v1_checkpoint: dict,
    cpp_parity_runner: Path,
    tmp_path: Path,
) -> None:
    net_v2, _ = load_r2d2_checkpoint_bin(v2_checkpoint["bin_path"], expected_version=2)
    bundle = generate_canonical_stimulus("v2_parity", seed=2026, num_rounds=512, noise_family="abrupt_switch")
    sx = np.array([e.s_x for e in bundle.events], dtype=np.uint8)
    sz = np.array([e.s_z for e in bundle.events], dtype=np.uint8)

    est = SequentialPosteriorEstimator()
    obs_b = ObservationBuilder()
    obs_rows = []
    py_outs = []
    h, c = net_v2.zero_state()
    for ep in range(2):
        pkt = est.step_from_syndrome_windows(sx[ep * 256 : (ep + 1) * 256], sz[ep * 256 : (ep + 1) * 256])
        obs82 = obs_b.build_from_posterior_and_syndromes(pkt.to_layer2_dict())["observation_82"]
        validate_observation_v2(obs82, strict_probabilities=True)
        obs_rows.append(obs82)
        st = net_v2.step(obs82, h, c)
        h, c = st["h_next"], st["c_next"]
        py_outs.append(st)

    in_csv = tmp_path / "obs82.csv"
    out_csv = tmp_path / "cpp_out.csv"
    in_csv.write_text("\n".join(",".join(f"{x:.17g}" for x in r) for r in obs_rows) + "\n", encoding="utf-8")
    subprocess.run([str(cpp_parity_runner), str(v2_checkpoint["bin_path"]), str(in_csv), str(out_csv)], check=True)

    lines = [ln for ln in out_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    for idx, ln in enumerate(lines):
        vals = [float(x) for x in ln.split(",")]
        assert int(vals[0]) == py_outs[idx]["action_id"]
        assert abs(vals[1] - py_outs[idx]["state_value"]) < 1e-5
        assert np.max(np.abs(np.array(vals[4:10]) - np.asarray(py_outs[idx]["q_values"]))) < 1e-10
        assert np.max(np.abs(np.array(vals[10:19]) - np.asarray(py_outs[idx]["qubit_gains"]))) < 1e-10

    # Permutation changes policy Q-values (proves exact ordering dependency)
    perm_obs = obs_rows[1].copy()
    perm_obs[:21] = perm_obs[:21][::-1]
    h0, c0 = net_v2.zero_state()
    q_orig = np.asarray(net_v2.step(obs_rows[1], h0, c0)["q_values"])
    q_perm = np.asarray(net_v2.step(perm_obs, h0, c0)["q_values"])
    assert np.max(np.abs(q_orig - q_perm)) > 1e-4

    # Incompatible V1 checkpoint must be rejected by V2 runtime (S01)
    subprocess.run([str(cpp_parity_runner), "--expect-fail-v2", str(v1_checkpoint["bin_path"])], check=True)


@pytest.mark.integration
@pytest.mark.publication
def test_l3_daemon_activates_82d_v2_runtime_and_logs_fingerprint(
    daemon_bin: Path,
    v2_checkpoint: dict,
    v1_checkpoint: dict,
    live_bridge_socket: Path,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    metrics_v2 = tmp_path / "daemon_v2.json"
    trace_v2 = tmp_path / "daemon_v2_trace.jsonl"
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
            "--controller-model-version",
            "2",
            "--rounds",
            "1024",
            "--window",
            "256",
            "--seed",
            "2026",
            "--metrics-out",
            str(metrics_v2),
            "--trace-out",
            str(trace_v2),
        ],
        cwd=str(repo_root),
        check=True,
        timeout=30,
    )
    rep = json.loads(metrics_v2.read_text(encoding="utf-8"))
    assert rep["r2d2_checkpoint_loaded"] is True
    assert rep["used_v2_controller"] is True
    assert rep["runtime_model_version"] == 2
    assert rep["observation_dimension"] == 82
    assert rep["r2d2_checkpoint_fingerprint"] == v2_checkpoint["fingerprint"]

    trace_rows = [json.loads(ln) for ln in trace_v2.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(trace_rows) == rep["epochs_completed"]
    assert all(r["used_v2_controller"] is True and r["observation_dim"] == 82 for r in trace_rows)

    # Reject V1 checkpoint when model-version 2 is enforced
    bad = subprocess.run(
        [
            str(daemon_bin),
            "--backend",
            "sim",
            "--scenario",
            "stationary_noise",
            "--controller-mode",
            "avid_r2d2",
            "--controller-model-version",
            "2",
            "--checkpoint",
            str(v1_checkpoint["bin_path"]),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert "FATAL" in bad.stderr
