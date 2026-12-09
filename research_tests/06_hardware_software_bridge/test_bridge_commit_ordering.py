"""Bridge 6 Transaction Ordering, Duplicate & Active-Bank Protection Tests (`06_hardware_software_bridge`)."""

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
def test_bridge_enforces_strict_commit_ordering_and_unique_tx_ids(
    bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    """Duplicate, out-of-order, and invalid commit operations are rejected without incrementing epoch."""
    sock = Path(f"/tmp/avid_ord_{os.getpid()}.sock")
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
        assert sock.exists()

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(str(sock))
            f = s.makefile()

            def _rpc(obj: dict) -> dict:
                s.sendall((json.dumps(obj) + "\n").encode("utf-8"))
                return json.loads(f.readline())

            # Reset RTL cleanly
            r0 = _rpc({"protocol_version": 1, "session_id": 50, "transaction_id": 1, "operation": "RESET", "data": "0xA"})
            assert r0["status"] == "OK"

            # Valid commit increments epoch from 0 -> 1 (use tx_id=10 so tx_id=5 is strictly out-of-order)
            c1 = _rpc({"protocol_version": 1, "session_id": 50, "transaction_id": 10, "operation": "MMIO_WRITE", "address": "0x048", "data": "0x1", "byte_enable": "0x1"})
            assert c1["status"] == "OK"

            # Duplicate tx_id must fail without mutating active epoch
            dup = _rpc({"protocol_version": 1, "session_id": 50, "transaction_id": 10, "operation": "MMIO_WRITE", "address": "0x048", "data": "0x1", "byte_enable": "0x1"})
            assert dup["status"] == "ERR_DUPLICATE_TX_ID"

            # Unseen out-of-order tx_id (< latest=10) must fail with ERR_OUT_OF_ORDER_TX_ID
            ooo = _rpc({"protocol_version": 1, "session_id": 50, "transaction_id": 5, "operation": "MMIO_WRITE", "address": "0x048", "data": "0x1", "byte_enable": "0x1"})
            assert ooo["status"] == "ERR_OUT_OF_ORDER_TX_ID"

            # Confirm RTL epoch stayed strictly at 1
            ep = _rpc({"protocol_version": 1, "session_id": 50, "transaction_id": 11, "operation": "MMIO_READ", "address": "0x050"})
            assert ep["status"] == "OK" and int(ep["rdata"], 16) == 1
            f.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)
        sock.unlink(missing_ok=True)
