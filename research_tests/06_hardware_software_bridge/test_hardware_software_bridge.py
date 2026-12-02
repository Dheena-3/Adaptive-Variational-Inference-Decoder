"""Category 06: Bridge 6 — Layer 4 HAL/MMIO/AXI/QEMU-Verilator Co-Simulation Bridge (`06_hardware_software_bridge`)."""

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
def test_bridge_mmio_axi_reconnect_and_out_of_order_rejection(
    bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    sock_path = Path(f"/tmp/avid_hsb_{os.getpid()}.sock")
    sock_path.unlink(missing_ok=True)
    tx_log = tmp_path / "bridge6_tx.jsonl"
    metrics_p = tmp_path / "bridge6_metrics.json"
    srv = subprocess.Popen(
        [
            str(bridge_bins["bridge"]),
            "--socket",
            str(sock_path),
            "--tx-log",
            str(tx_log),
            "--metrics-out",
            str(metrics_p),
            "--allow-negative-tests",
            "--max-clients",
            "6",
        ],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(100):
            if sock_path.exists():
                break
            time.sleep(0.02)
        assert sock_path.exists()

        # Run C++ M3 transaction, chunked write, invalid register/syndrome, and reconnect suite
        res = subprocess.run(
            [str(bridge_bins["test_bridge_transactions"]), str(sock_path)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "passed" in res.stdout

        # Interrupted / truncated frame must reject cleanly and allow subsequent valid frame (S09)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(str(sock_path))
            f = s.makefile()
            s.sendall(b'{"protocol_version":1,"session_id":777,"transaction_id":1,"operation":\n')
            bad = json.loads(f.readline())
            assert bad["status"] == "ERR_MALFORMED_JSON"

            ok_req = {"protocol_version": 1, "session_id": 777, "transaction_id": 2, "operation": "MMIO_READ", "address": "0x00000050"}
            s.sendall((json.dumps(ok_req) + "\n").encode("utf-8"))
            good = json.loads(f.readline())
            assert good["status"] == "OK"
            f.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)
        sock_path.unlink(missing_ok=True)

    bm = json.loads(metrics_p.read_text(encoding="utf-8"))
    assert bm["total_transactions"] > 10
    assert bm["rejected_transactions"] >= 1


@pytest.mark.integration
def test_l4_validated_evidence_present(repo_root: Path) -> None:
    l4_rep = repo_root / "validation" / "layer4" / "reports" / "layer4_validation_report.md"
    assert l4_rep.is_file() and l4_rep.stat().st_size > 500
