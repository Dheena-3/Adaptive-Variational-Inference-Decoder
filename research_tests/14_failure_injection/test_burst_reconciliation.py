"""Category 14 Failure Injection: Burst & Delayed-Commit Reconciliation (`14_failure_injection`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import pytest


@pytest.mark.integration
@pytest.mark.rtl
def test_burst_and_delayed_commit_reconciliation_exact_accounting(
    daemon_bin: Path, bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    """Verify burst stress + delayed commit scheduling reconcile all commits & RTL epochs."""
    sock = Path(f"/tmp/avid_fi_burst_{os.getpid()}.sock")
    sock.unlink(missing_ok=True)
    dm_path = tmp_path / "fi_burst_daemon.json"
    tr_path = tmp_path / "fi_burst_trace.jsonl"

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

        subprocess.run(
            [
                str(daemon_bin),
                "--backend", "sim",
                "--socket", str(sock),
                "--scenario", "burst",
                "--controller-mode", "avid_r2d2",
                "--controller-model-version", "2",
                "--commit-delay", "32",
                "--rounds", "1536",
                "--window", "256",
                "--seed", "1401",
                "--metrics-out", str(dm_path),
                "--trace-out", str(tr_path),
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
    assert dm["epoch_commit_reconciled"] is True
    assert dm["commit_audit"]["commit_request_count"] == dm["commit_audit"]["commit_ack_count"]
    assert dm["weight_bank_commits"] == dm["initial_boot_commits"] + dm["adaptive_epoch_commits"]
    assert dm["hal_rejected_transactions"] == 0
