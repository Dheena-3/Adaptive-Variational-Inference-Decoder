"""Category 14 Failure Injection: Full Recovery & Reconciliation After RTL/Daemon Reset (`14_failure_injection`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import pytest


@pytest.mark.integration
@pytest.mark.rtl
def test_mid_run_reset_clears_state_and_reconciles_subsequent_epochs(
    daemon_bin: Path, bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    """Mid-run RTL reset clears hw_epoch counters and resumes clean committed adaptation afterward."""
    sock = Path(f"/tmp/avid_fi_rst_{os.getpid()}.sock")
    sock.unlink(missing_ok=True)
    dm_path = tmp_path / "fi_reset.json"
    tr_path = tmp_path / "fi_reset_trace.jsonl"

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
        subprocess.run(
            [
                str(daemon_bin),
                "--backend", "sim",
                "--socket", str(sock),
                "--scenario", "reset_recovery",
                "--controller-mode", "avid_r2d2",
                "--controller-model-version", "2",
                "--rounds", "1536",
                "--window", "256",
                "--seed", "1407",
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
    assert int(dm["reset_cleared_commits"]) >= 1
    assert dm["epoch_commit_reconciled"] is True
    assert dm["commit_audit"]["commit_request_count"] == dm["commit_audit"]["commit_ack_count"]
    assert dm["hal_rejected_transactions"] == 0
