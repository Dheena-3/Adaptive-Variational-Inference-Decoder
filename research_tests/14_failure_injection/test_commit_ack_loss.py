"""Category 14 Failure Injection: Commit Ack Loss Detection (`14_failure_injection`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import time
import pytest


@pytest.mark.integration
@pytest.mark.rtl
def test_commit_ack_loss_is_detected_and_not_counted_as_reconciled(
    bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    """Deliberately dropping/aborting a commit transaction prevents false commit reconciliation."""
    sock = Path(f"/tmp/avid_ackloss_{os.getpid()}.sock")
    sock.unlink(missing_ok=True)
    srv = subprocess.Popen(
        [str(bridge_bins["bridge"]), "--socket", str(sock), "--allow-negative-tests", "--max-clients", "3"],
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

        # Client 1 disconnects immediately after truncated COMMIT frame (simulating lost ack / torn commit)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s1:
            s1.connect(str(sock))
            s1.sendall(b'{"protocol_version":1,"session_id":91,"transaction_id":1,"operation":"MMIO_WRITE","address":"0x048","data":"0x1"')
            # No newline & close -> bridge never executes commit; no silent ack emitted

        # Client 2 verifies RTL hardware bank epoch remained unchanged at 0 and still responsive
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s2:
            s2.connect(str(sock))
            f2 = s2.makefile()
            s2.sendall((json.dumps({"protocol_version": 1, "session_id": 92, "transaction_id": 1, "operation": "MMIO_READ", "address": "0x050"}) + "\n").encode("utf-8"))
            resp = json.loads(f2.readline())
            assert resp["status"] == "OK"
            assert int(resp["rdata"], 16) == 0, "Lost commit unexpectedly advanced hardware epoch"

            # Subsequent valid decode keeps working uninterrupted (fast path unaffected)
            s2.sendall((json.dumps({"protocol_version": 1, "session_id": 92, "transaction_id": 2, "operation": "SYNDROME_TRANSFER", "data": "0x06"}) + "\n").encode("utf-8"))
            dec = json.loads(f2.readline())
            assert dec["status"] == "OK"
            f2.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)
        sock.unlink(missing_ok=True)
