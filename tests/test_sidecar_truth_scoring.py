"""Verify fail-closed replay and --truth-bin sidecar scoring in avid_daemon."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = REPO_ROOT / "verification" / "sachin" / "roadmap" / "pipeline_tests"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import exact_model as em


def _run_daemon_replay(
    daemon_bin: Path,
    bridge_bin: Path,
    tmp_path: Path,
    tag: str,
    mode: str,
    stim_bin: Path,
    truth_bin: Path | None,
    rounds: int = 512,
) -> dict:
    sock_path = Path(f"/tmp/avid_sidecar_{os.getpid()}_{tag}.sock")
    sock_path.unlink(missing_ok=True)
    metrics_path = tmp_path / f"{tag}.json"
    srv = subprocess.Popen(
        [str(bridge_bin), "--socket", str(sock_path), "--max-clients", "1"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            if sock_path.exists():
                break
            time.sleep(0.02)
        assert sock_path.exists(), f"Co-sim bridge socket missing: {sock_path}"
        cmd = [
            str(daemon_bin),
            "--backend", "sim",
            "--socket", str(sock_path),
            "--controller-mode", mode,
            "--stim-bin", str(stim_bin),
            "--rounds", str(rounds),
            "--window", "256",
            "--metrics-out", str(metrics_path),
        ]
        if truth_bin is not None:
            cmd.extend(["--truth-bin", str(truth_bin)])
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, capture_output=True, text=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    finally:
        srv.kill()
        srv.wait()
        sock_path.unlink(missing_ok=True)


def test_truth_bin_sidecar_and_fail_closed_replay(tmp_path: Path) -> None:
    daemon_bin = REPO_ROOT / "software" / "build_native" / "avid_daemon"
    bridge_bin = REPO_ROOT / "emulator" / "verilator" / "models" / "avid_cosim_bridge"
    assert daemon_bin.is_file(), f"Missing binary: {daemon_bin}"
    assert bridge_bin.is_file(), f"Missing RTL bridge binary: {bridge_bin}"

    stim_dir = tmp_path / "stim"
    meta = em.write_stimulus("correlated_noise", 512, 7001, str(stim_dir))
    sidecar_bin = stim_dir / meta["files"]["sidecar"]["path"]
    sidecar_truth = stim_dir / meta["files"]["sidecar"]["truth"]["path"]
    zeros_bin = stim_dir / meta["files"]["zeros"]["path"]
    seqno_bin = stim_dir / meta["files"]["seqno"]["path"]

    # 1. With --truth-bin: exact failure count matches exact_model reference
    m_static = _run_daemon_replay(daemon_bin, bridge_bin, tmp_path, "sidecar_static", "static", sidecar_bin, sidecar_truth)
    m_dp = _run_daemon_replay(daemon_bin, bridge_bin, tmp_path, "sidecar_dp", "joint_dp_proj", sidecar_bin, sidecar_truth)
    assert m_static["scoring_source"] == "sidecar"
    assert m_dp["scoring_source"] == "sidecar"
    assert m_static["decoded_rtl_transactions"] == 512
    assert m_static["validator_seq_gaps"] == 0
    assert m_dp["decoded_rtl_transactions"] == 512
    assert m_static["raw_static_b0_failures"] == meta["exact_static_failures_expected"]
    assert m_static["raw_avid_z_failures"] == meta["exact_static_failures_expected"]
    assert m_dp["raw_static_b0_failures"] == meta["exact_static_failures_expected"]

    # 2. Without --truth-bin (sidecar/zeros/seqno): fails closed to scoring_source="none"
    for name, stim_file in (("notruth", sidecar_bin), ("zeros", zeros_bin), ("seqno", seqno_bin)):
        m_none = _run_daemon_replay(daemon_bin, bridge_bin, tmp_path, name, "static", stim_file, None)
        assert m_none["scoring_source"] == "none"
        assert m_none["raw_static_b0_failures"] == 0
        assert m_none["raw_avid_z_failures"] == 0

    # 3. Invalid --truth-bin invocations must fail closed with exit code 2
    bad_no_stim = subprocess.run(
        [str(daemon_bin), "--controller-mode", "static", "--truth-bin", str(sidecar_truth)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert bad_no_stim.returncode == 2

    short_truth = tmp_path / "short.truth.u16"
    short_truth.write_bytes(b"\x00\x00\x01\x00")
    bad_len = subprocess.run(
        [str(daemon_bin), "--controller-mode", "static", "--stim-bin", str(sidecar_bin), "--truth-bin", str(short_truth)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert bad_len.returncode == 2
