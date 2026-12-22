"""Unit/integration test for the V3 --project-pairs / --no-project-pairs switch (Commit A / P-01).

Verifies on a single deterministic replay stream (correlated_noise, seed 124815, 4096 rounds, W=256):
  1. Mode D (default project_pairs=true) triggers non-zero pair-projection edits.
  2. Mode B (--no-project-pairs) records zero pair-projection edits and still commits updated weights.
  3. Mode B and Mode D agree on the fitted 21-D rates and pre-projection base Q7.8 weights.
  4. In Mode B, final Q7.8 weights equal base Q7.8 weights at every window.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DAEMON = REPO_ROOT / "software" / "build_native" / "avid_daemon"
BRIDGE_CANDIDATES = (
    REPO_ROOT / "emulator" / "verilator" / "models" / "avid_cosim_bridge",
    REPO_ROOT / "emulator" / "bridge" / "build" / "avid_cosim_bridge",
)


def _find_bridge() -> Path:
    for cand in BRIDGE_CANDIDATES:
        if cand.exists():
            return cand
    raise AssertionError(f"avid_cosim_bridge not found in any of: {BRIDGE_CANDIDATES}")


BRIDGE = None


def _wait_for_socket(br: subprocess.Popen[str], sock: Path, deadline_s: float = 20.0) -> None:
    end = time.monotonic() + deadline_s
    while not sock.exists():
        rc = br.poll()
        if rc is not None:
            err = (br.stderr.read() if br.stderr else "").strip()
            raise RuntimeError(f"bridge exited ({rc}) before socket {sock}: {err}")
        if time.monotonic() >= end:
            br.kill()
            br.wait()
            raise TimeoutError(f"bridge did not create {sock} within {deadline_s}s")
        time.sleep(0.05)


def _run_daemon(tmpdir: Path, tag: str, extra_args: list[str]) -> tuple[dict, list[dict]]:
    bridge = _find_bridge()
    assert DAEMON.exists(), f"Missing native daemon binary: {DAEMON}"
    sock = tmpdir / f"{tag}.sock"
    metrics_p = tmpdir / f"{tag}.metrics.json"
    diag_p = tmpdir / f"{tag}.diag.jsonl"
    br = subprocess.Popen(
        [str(bridge), "--socket", str(sock)],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_socket(br, sock)
        cmd = [
            str(DAEMON),
            "--backend", "sim",
            "--socket", str(sock),
            "--scenario", "correlated_noise",
            "--controller-mode", "joint_dp_proj",
            "--rounds", "4096",
            "--window", "256",
            "--seed", "124815",
            "--commit-delay", "0",
            "--metrics-out", str(metrics_p),
            "--diag-window-out", str(diag_p),
            *extra_args,
        ]
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
        assert res.returncode == 0, res.stderr[-500:]
    finally:
        if br.poll() is None:
            br.kill()
            br.wait()
        if sock.exists():
            os.remove(sock)
    metrics = json.loads(metrics_p.read_text(encoding="utf-8"))
    diag = [json.loads(ln) for ln in diag_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return metrics, diag


def test_project_pairs_switch_mode_b_vs_mode_d() -> None:
    with tempfile.TemporaryDirectory(prefix="avid_pp_test_") as td:
        tmp = Path(td)
        m_d, d_d = _run_daemon(tmp, "mode_d", [])
        m_b, d_b = _run_daemon(tmp, "mode_b", ["--no-project-pairs"])

    assert m_d["project_pairs"] is True
    assert m_b["project_pairs"] is False
    assert m_d["pair_projection_edits"] > 0
    assert m_b["pair_projection_edits"] == 0
    assert m_b["weight_bank_commits"] > 1
    assert len(d_d) == len(d_b) and len(d_d) >= 15

    # First window feeds identical syndromes before any weight-dependent change; all windows keep base==final in B.
    for row_b in d_b:
        assert row_b["pair_edits_z"] == 0
        assert row_b["pair_edits_x"] == 0
        assert row_b["base_q78_z"] == row_b["final_q78_z"]

    # Check matching fitted 21-D rates and pre-projection base weights across every window.
    for row_d, row_b in zip(d_d, d_b):
        assert row_b["base_q78_z"] == row_d["base_q78_z"]
        for a, b in zip(row_d["theta_z"], row_b["theta_z"]):
            assert abs(a - b) <= 1e-7
