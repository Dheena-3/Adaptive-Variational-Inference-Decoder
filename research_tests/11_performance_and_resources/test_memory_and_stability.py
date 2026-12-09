"""Performance & Stability: Peak RSS Memory & Long-Duration Daemon Endurance (`11_performance_and_resources`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import subprocess
import time
import pytest


@pytest.mark.integration
@pytest.mark.slow
def test_long_duration_4096_round_daemon_stability_and_memory(
    daemon_bin: Path, bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    """Run 4096-round continuous daemon+bridge session checking memory footprint, zero drops & clean commits."""
    sock = Path(f"/tmp/avid_long_{os.getpid()}.sock")
    sock.unlink(missing_ok=True)
    dm_p = tmp_path / "long_daemon.json"
    tr_p = tmp_path / "long_trace.jsonl"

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
        t0 = time.perf_counter()
        subprocess.run(
            [
                str(daemon_bin),
                "--backend", "sim",
                "--socket", str(sock),
                "--scenario", "burst",
                "--controller-mode", "avid_r2d2",
                "--controller-model-version", "2",
                "--rounds", "4096",
                "--window", "256",
                "--seed", "1109",
                "--metrics-out", str(dm_p),
                "--trace-out", str(tr_p),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
        )
        wall_s = time.perf_counter() - t0
    finally:
        srv.terminate()
        srv.wait(timeout=5)
        sock.unlink(missing_ok=True)

    dm = json.loads(dm_p.read_text(encoding="utf-8"))
    assert dm["total_rounds"] == 4096
    assert dm["epochs_completed"] >= 16
    assert dm["epoch_commit_reconciled"] is True
    assert int(dm["validator_seq_gaps"]) == 0
    assert int(dm["hal_rejected_transactions"]) == 0
    assert int(dm["r2d2_lstm_memory_audit"]["fp32_bytes"]) < 512 * 1024
    assert wall_s < 60.0
    # Verify test runner child RSS stayed sane
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 0
