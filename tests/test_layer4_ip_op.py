"""Layer 4 IP/OP Validation Suite: HAL <-> Co-Simulation Bridge <-> RTL Pin Driver."""
from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import time


def test_layer4_bridge_ip_op_protocol(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    model_dir = repo_root / "emulator" / "verilator" / "models"
    bridge_bin = model_dir / "avid_cosim_bridge"
    m3_bin = model_dir / "test_bridge_transactions"
    assert bridge_bin.exists() and m3_bin.exists()

    sock_path = tmp_path / "layer4_test.sock"
    trace_path = tmp_path / "layer4_trace.jsonl"
    proc = subprocess.Popen(
        [str(bridge_bin), "--socket", str(sock_path), "--tx-log", str(trace_path), "--max-clients", "5"],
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

        # Run full C++ M3 HAL <-> Bridge transaction suite
        res = subprocess.run([str(m3_bin), str(sock_path)], cwd=str(repo_root), capture_output=True, text=True, check=True)
        assert res.returncode == 0

        # Direct raw JSON protocol IP -> OP check (SYNDROME_TRANSFER for q4 Z error sx=0x6 -> corr_z=0x010)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(str(sock_path))
            f = s.makefile()
            req = {"protocol_version": 1, "session_id": 88, "transaction_id": 99001, "operation": "SYNDROME_TRANSFER", "address": "0x00000000", "data": "0x0006", "tlast": 1, "byte_enable": 3}
            s.sendall((json.dumps(req) + "\n").encode("utf-8"))
            resp = json.loads(f.readline())
            assert resp["status"] == "OK"
            assert resp["transaction_id"] == 99001
            assert int(resp["bp_cycles"]) in (17, 22, 27, 12, 7)
            assert int(resp["corr_z"], 16) == 0x0010

            # Invalid raw UTF-8 (lone 0xFF) must be rejected as ERR_MALFORMED_JSON without consuming session state
            bad_utf8 = b'{"protocol_version":1,"session_id":555,"transaction_id":1,"operation":"BAD_' + b"\xff" + b'OP"}\n'
            s.sendall(bad_utf8)
            bad_resp = json.loads(f.readline())
            assert bad_resp["status"] == "ERR_MALFORMED_JSON"

            # After >260 consecutive transactions, replaying the earliest ID still returns ERR_DUPLICATE_TX_ID
            for tid in range(100, 370):
                r2 = {"protocol_version": 1, "session_id": 89, "transaction_id": tid, "operation": "MMIO_READ", "address": "0x00000050"}
                s.sendall((json.dumps(r2) + "\n").encode("utf-8"))
                assert json.loads(f.readline())["status"] == "OK"
            replay = {"protocol_version": 1, "session_id": 89, "transaction_id": 100, "operation": "MMIO_READ", "address": "0x00000050"}
            s.sendall((json.dumps(replay) + "\n").encode("utf-8"))
            assert json.loads(f.readline())["status"] == "ERR_DUPLICATE_TX_ID"

            # Sparse gapped boundary: >256 disjoint intervals retire [0, 1] into retired_floor=1;
            # replaying retired 0 is rejected deterministically as ERR_OUT_OF_ORDER_TX_ID in O(1) space
            gapped_ids = [0, 1] + list(range(3, 520, 2))
            for tid in gapped_ids:
                rg = {"protocol_version": 1, "session_id": 90, "transaction_id": tid, "operation": "MMIO_READ", "address": "0x00000050"}
                s.sendall((json.dumps(rg) + "\n").encode("utf-8"))
                assert json.loads(f.readline())["status"] == "OK"
            gapped_replay = {"protocol_version": 1, "session_id": 90, "transaction_id": 0, "operation": "MMIO_READ", "address": "0x00000050"}
            s.sendall((json.dumps(gapped_replay) + "\n").encode("utf-8"))
            assert json.loads(f.readline())["status"] == "ERR_OUT_OF_ORDER_TX_ID"
            f.close()
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    # Every line in layer4_trace.jsonl (including injected quote/newline op) must parse as valid JSON
    trace_lines = [ln for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(trace_lines) > 10
    parsed = [json.loads(ln) for ln in trace_lines]
    assert any(r["op"] == 'BAD"\nOP' and r["status"] == "ERR_UNKNOWN_OP" for r in parsed)
