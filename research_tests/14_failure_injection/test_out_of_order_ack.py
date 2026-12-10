"""Category 14 Failure Injection: Out-of-Order Ack / Transaction ID Rejection (`14_failure_injection`)."""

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
def test_out_of_order_transaction_id_rejected_safely(
    bridge_bins: dict, repo_root: Path
) -> None:
    """Out-of-order transaction_id is rejected and subsequent monotonic tx continues normally."""
    sock = Path(f"/tmp/avid_fi_ooo_{os.getpid()}.sock")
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

            assert _rpc({"protocol_version": 1, "session_id": 12, "transaction_id": 10, "operation": "MMIO_WRITE", "address": "0x048", "data": "0x1", "byte_enable": "0x1"})["status"] == "OK"
            ooo = _rpc({"protocol_version": 1, "session_id": 12, "transaction_id": 5, "operation": "MMIO_WRITE", "address": "0x048", "data": "0x1", "byte_enable": "0x1"})
            assert ooo["status"] == "ERR_OUT_OF_ORDER_TX_ID"
            ok = _rpc({"protocol_version": 1, "session_id": 12, "transaction_id": 11, "operation": "MMIO_READ", "address": "0x050"})
            assert ok["status"] == "OK" and int(ok["rdata"], 16) == 1
            f.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)
        sock.unlink(missing_ok=True)
