"""End-to-End Live Burst Stress & Post-Burst Recovery Reconciliation (`08_end_to_end`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import pytest


@pytest.mark.integration
@pytest.mark.rtl
@pytest.mark.publication
def test_live_burst_stress_reconciliation_and_nonblocking_fastpath(
    daemon_bin: Path, bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    """Burst scenario reconciles 100% of commit requests, acks, and RTL bank versions cleanly."""
    sock = Path(f"/tmp/avid_burst_{os.getpid()}.sock")
    sock.unlink(missing_ok=True)
    bm_path = tmp_path / "burst_bridge_metrics.json"
    dm_path = tmp_path / "burst_daemon_metrics.json"
    trace_path = tmp_path / "burst_daemon_trace.jsonl"

    srv = subprocess.Popen(
        [
            str(bridge_bins["bridge"]),
            "--socket", str(sock),
            "--metrics-out", str(bm_path),
            "--max-clients", "2",
        ],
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

        subprocess.run(
            [
                str(daemon_bin),
                "--backend", "sim",
                "--socket", str(sock),
                "--scenario", "burst",
                "--controller-mode", "avid_r2d2",
                "--controller-model-version", "2",
                "--calibration-mode", "on",
                "--calibration-shots", "256",
                "--rounds", "1536",
                "--window", "256",
                "--seed", "70002",
                "--metrics-out", str(dm_path),
                "--trace-out", str(trace_path),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
        )
    finally:
        srv.terminate()
        srv.wait(timeout=5)
        sock.unlink(missing_ok=True)

    dm = json.loads(dm_path.read_text(encoding="utf-8"))
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    traces = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    assert dm["epoch_commit_reconciled"] is True
    assert dm["hal_rejected_transactions"] == 0
    assert bm["rejected_transactions"] == 0
    assert dm["commit_audit"]["commit_request_count"] == dm["commit_audit"]["commit_ack_count"]
    assert int(bm["final_epoch_count"]) == int(dm["weight_bank_commits"])
    assert int(dm["fast_burst_subepoch_adaptations"]) >= 1
    assert float(dm["bp_core_cycles_max"]) <= 45.0
    assert any(tr["commit_acked"] and int(tr["safety_state"]) == 0 for tr in traces)
