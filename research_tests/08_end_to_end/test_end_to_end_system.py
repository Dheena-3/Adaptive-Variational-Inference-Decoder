"""Category 08: End-to-End 5-Layer System Integration & Matched Comparisons (`08_end_to_end`)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import pytest

from common.paths import RESEARCH_ROOT
from simulation.stimulus.canonical_stream import (
    export_stimulus_bundle,
    generate_canonical_stimulus,
    replay_stimulus_binary,
    strip_truth_for_decoder,
)


def _run_daemon_cfg(
    daemon_bin: Path,
    sock_path: Path,
    stim_bin: Path,
    rounds: int,
    seed: int,
    mode: str,
    model_version: int,
    cal_mode: str,
    cal_shots: int,
    metrics_out: Path,
    trace_out: Path,
    repo_root: Path,
) -> dict:
    cmd = [
        str(daemon_bin),
        "--backend", "sim",
        "--socket", str(sock_path),
        "--controller-mode", mode,
        "--controller-model-version", str(model_version),
        "--calibration-mode", cal_mode,
        "--calibration-shots", str(cal_shots),
        "--stim-bin", str(stim_bin),
        "--rounds", str(rounds),
        "--seed", str(seed),
        "--metrics-out", str(metrics_out),
        "--trace-out", str(trace_out),
    ]
    subprocess.run(cmd, cwd=str(repo_root), check=True, capture_output=True, text=True)
    return json.loads(metrics_out.read_text(encoding="utf-8"))


@pytest.mark.integration
@pytest.mark.publication
def test_e2e_matched_c0_c1_c2_canonical_replay_with_bridge_and_v2(
    daemon_bin: Path,
    bridge_bins: dict,
    v2_checkpoint: dict,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    """I01-I05: Single canonical binary stimulus replayed byte-for-byte across C0, C1, C2."""
    rounds = 1024
    bundle = generate_canonical_stimulus(
        trial_id="e2e_matched_hotpair",
        seed=20261119,
        num_rounds=rounds,
        noise_family="hot_pair",
        correlation_strength=0.10,
        hot_pair_idx=3,
        readout_flip_prob=0.002,
    )
    exported = export_stimulus_bundle(bundle, tmp_path / "stim")
    stim_bin = Path(exported["bin"])
    sha_expected = bundle.binary_sha256

    replayed = replay_stimulus_binary(stim_bin)
    assert replayed["num_packets"] == rounds
    assert replayed["binary_sha256"] == sha_expected
    assert replayed["distance"] == 3
    manifest = json.loads(Path(exported["manifest"]).read_text(encoding="utf-8"))
    assert manifest["seed"] == 20261119
    dec_only = bundle.decoder_view()
    assert len(dec_only) == rounds
    assert "err_z_mask" not in strip_truth_for_decoder({**dec_only[0], "err_z_mask": 0})

    def _run_isolated_arm(arm: str, mode: str, cal_mode: str, cal_shots: int) -> dict:
        sock = Path(f"/tmp/avid_e2e_{os.getpid()}_{arm}.sock")
        sock.unlink(missing_ok=True)
        srv = subprocess.Popen(
            [str(bridge_bins["bridge"]), "--socket", str(sock), "--max-clients", "2"],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for _ in range(100):
                if sock.exists():
                    break
                time.sleep(0.02)
            assert sock.exists()
            return _run_daemon_cfg(
                daemon_bin, sock, stim_bin, rounds, 20261119,
                mode=mode, model_version=2, cal_mode=cal_mode, cal_shots=cal_shots,
                metrics_out=tmp_path / f"{arm}_metrics.json",
                trace_out=tmp_path / f"{arm}_trace.jsonl",
                repo_root=repo_root,
            )
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
            sock.unlink(missing_ok=True)

    m_c0 = _run_isolated_arm("c0", "static", "off", 0)
    m_c1 = _run_isolated_arm("c1", "avid_r2d2", "off", 0)
    m_c2 = _run_isolated_arm("c2", "avid_r2d2", "on", 256)

    for tag, m in (("C0", m_c0), ("C1", m_c1), ("C2", m_c2)):
        assert m["stim_stream_header_detected"] is True, f"{tag} missed 0xAAEC0001 header"
        assert m["syndrome_source"] == "stim_binary_stream"
        assert m["total_rounds"] == rounds
        assert m["decoded_rtl_transactions"] > 0
        assert m["hal_rejected_transactions"] == 0
        assert m["epoch_commit_reconciled"] is True

    # Verify V2 active runtime proof on C1 and C2
    for tag, m in (("C1", m_c1), ("C2", m_c2)):
        assert m["used_v2_controller"] is True, f"{tag} did not execute V2 controller"
        assert m["runtime_model_version"] == 2
        assert m["observation_dimension"] == 82
        assert m["r2d2_checkpoint_loaded"] is True
        assert m["r2d2_checkpoint_fingerprint"] == v2_checkpoint["fingerprint"]
        assert m["commit_audit"]["commit_request_count"] > 0
        assert m["commit_audit"]["commit_ack_count"] == m["commit_audit"]["commit_request_count"]
        assert (
            m["commit_audit"]["active_bank_checksum_after"]
            != m["commit_audit"]["active_bank_checksum_before"]
        )

    # C1 vs C2 calibration provenance difference
    assert m_c1["calibration"]["status"] in ("off", "disabled", "incomplete")
    assert m_c1["calibration"]["shot_count"] == 0
    assert m_c2["calibration"]["status"] == "success"
    assert m_c2["calibration"]["shot_count"] == 256
    assert len(m_c2["calibration"]["calibration_id"]) > 0
    assert len(m_c2["calibration"]["input_hash"]) >= 8
    int(m_c2["calibration"]["input_hash"], 16)

    # Check per-epoch JSONL trace contract on C2
    trace_lines = (tmp_path / "c2_trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(trace_lines) >= 2
    first_rec = json.loads(trace_lines[0])
    assert first_rec["used_v2_controller"] is True
    assert first_rec["observation_dim"] == 82
    assert first_rec["calibration_id"] == m_c2["calibration"]["calibration_id"]


@pytest.mark.integration
def test_e2e_nonstationary_drift_and_fastpath_nonblocking(
    daemon_bin: Path,
    live_bridge_socket: Path,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    """I06-I08: Non-stationary regime shift + bounded fast-path RTL cycles under slow adaptation."""
    rounds = 1536
    bundle = generate_canonical_stimulus(
        trial_id="e2e_drift_abrupt",
        seed=20261120,
        num_rounds=rounds,
        noise_family="abrupt_switch",
        correlation_strength=0.14,
        hot_pair_idx=3,
        readout_flip_prob=0.002,
    )
    exported = export_stimulus_bundle(bundle, tmp_path / "drift")
    stim_bin = Path(exported["bin"])

    m = _run_daemon_cfg(
        daemon_bin, live_bridge_socket, stim_bin, rounds, 20261120,
        mode="avid_r2d2", model_version=2, cal_mode="on", cal_shots=256,
        metrics_out=tmp_path / "drift_metrics.json",
        trace_out=tmp_path / "drift_trace.jsonl",
        repo_root=repo_root,
    )
    assert m["adaptive_epoch_commits"] >= 2
    assert m["epoch_commit_reconciled"] is True
    # Fast-path RTL BP cycles per round remain strictly deterministic and well-bounded (5*K + 2)
    assert 7.0 <= float(m["bp_core_cycles_mean"]) <= 45.0
    assert int(m["bp_core_cycles_max"]) <= 45
    assert float(m["slow_loop_cpu_utilization_10ms_pct"]) < 100.0


@pytest.mark.integration
def test_e2e_calibration_off_and_v1_compat_regression(
    daemon_bin: Path,
    live_bridge_socket: Path,
    v1_checkpoint: dict,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    """I09-I10: Verify --calibration-mode off fallback and V1 8-D backwards compatibility."""
    rounds = 512
    bundle = generate_canonical_stimulus(
        trial_id="e2e_v1_compat",
        seed=20261121,
        num_rounds=rounds,
        noise_family="stationary",
        correlation_strength=0.004,
    )
    exported = export_stimulus_bundle(bundle, tmp_path / "v1compat")
    stim_bin = Path(exported["bin"])

    m_v1 = _run_daemon_cfg(
        daemon_bin, live_bridge_socket, stim_bin, rounds, 20261121,
        mode="avid_r2d2", model_version=1, cal_mode="off", cal_shots=0,
        metrics_out=tmp_path / "v1_metrics.json",
        trace_out=tmp_path / "v1_trace.jsonl",
        repo_root=repo_root,
    )
    assert m_v1["used_v2_controller"] is False
    assert m_v1["runtime_model_version"] == 1
    assert m_v1["observation_dimension"] == 8
    assert m_v1["r2d2_checkpoint_loaded"] is True
    assert m_v1["r2d2_checkpoint_fingerprint"] == v1_checkpoint["fingerprint"]
    assert m_v1["hal_rejected_transactions"] == 0
