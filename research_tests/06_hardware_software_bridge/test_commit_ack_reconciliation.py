"""Bridge 6 Commit Request/Acknowledgement & Active-Bank Reconciliation Tests (`06_hardware_software_bridge`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import pytest


@pytest.mark.integration
@pytest.mark.rtl
def test_daemon_commit_request_ack_and_bank_reconciliation(
    daemon_bin: Path, bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    """Every commit request maps 1:1 to a sequential hardware epoch ack and checksum update."""
    sock = Path(f"/tmp/avid_rec_{os.getpid()}.sock")
    sock.unlink(missing_ok=True)
    tx_log = tmp_path / "rec_bridge_tx.jsonl"
    b_metrics = tmp_path / "rec_bridge_metrics.json"
    d_metrics = tmp_path / "rec_daemon.json"
    d_trace = tmp_path / "rec_daemon_trace.jsonl"

    srv = subprocess.Popen(
        [
            str(bridge_bins["bridge"]),
            "--socket", str(sock),
            "--tx-log", str(tx_log),
            "--metrics-out", str(b_metrics),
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
                "--scenario", "correlated_pauli_events",
                "--controller-mode", "avid_r2d2",
                "--controller-model-version", "2",
                "--calibration-mode", "on",
                "--calibration-shots", "256",
                "--rounds", "1536",
                "--window", "256",
                "--seed", "6101",
                "--metrics-out", str(d_metrics),
                "--trace-out", str(d_trace),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
        )
    finally:
        srv.terminate()
        srv.wait(timeout=5)
        sock.unlink(missing_ok=True)

    dm = json.loads(d_metrics.read_text(encoding="utf-8"))
    bm = json.loads(b_metrics.read_text(encoding="utf-8"))
    traces = [json.loads(ln) for ln in d_trace.read_text(encoding="utf-8").splitlines() if ln.strip()]

    assert dm["epoch_commit_reconciled"] is True
    assert dm["commit_audit"]["commit_request_count"] == dm["commit_audit"]["commit_ack_count"]
    assert dm["weight_bank_commits"] == dm["initial_boot_commits"] + dm["adaptive_epoch_commits"]
    assert int(bm["final_epoch_count"]) == int(dm["weight_bank_commits"])
    assert int(bm["rejected_transactions"]) == 0

    req_ids = [t["request_id"] for t in traces if t["commit_requested"]]
    assert len(req_ids) == len(set(req_ids)) >= 2
    prev_ep = 1
    for tr in traces:
        if tr["commit_requested"]:
            assert tr["commit_acked"] is True
            assert int(tr["hw_epoch"]) == prev_ep + 1
            prev_ep = int(tr["hw_epoch"])
