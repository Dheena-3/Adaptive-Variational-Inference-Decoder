"""Category 14 Failure Injection: Duplicate Commit Rejection (`14_failure_injection`)."""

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
def test_duplicate_commit_transaction_rejected_and_bank_unchanged(
    bridge_bins: dict, repo_root: Path
) -> None:
    """Duplicate transaction_id on a COMMIT write is rejected cleanly without double-applying."""
    sock = Path(f"/tmp/avid_fi_dup_{os.getpid()}.sock")
    sock.unlink(missing_ok=True)
    srv = subprocess.Popen(
        [str(bridge_bins["bridge"]), "--socket", str(sock), "--allow-negative-tests", "--max-clients", "2"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.02)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(str(sock))
            f = s.makefile()

            def _rpc(obj: dict) -> dict:
                s.sendall((json.dumps(obj) + "\n").encode("utf-8"))
                return json.loads(f.readline())

            assert _rpc({"protocol_version": 1, "session_id": 11, "transaction_id": 1, "operation": "RESET", "data": "0xA"})["status"] == "OK"
            assert _rpc({"protocol_version": 1, "session_id": 11, "transaction_id": 2, "operation": "MMIO_WRITE", "address": "0x048", "data": "0x1", "byte_enable": "0x1"})["status"] == "OK"
            dup = _rpc({"protocol_version": 1, "session_id": 11, "transaction_id": 2, "operation": "MMIO_WRITE", "address": "0x048", "data": "0x1", "byte_enable": "0x1"})
            assert dup["status"] == "ERR_DUPLICATE_TX_ID"
            ep = _rpc({"protocol_version": 1, "session_id": 11, "transaction_id": 3, "operation": "MMIO_READ", "address": "0x050"})
            assert ep["status"] == "OK" and int(ep["rdata"], 16) == 1
            f.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)
        sock.unlink(missing_ok=True)
