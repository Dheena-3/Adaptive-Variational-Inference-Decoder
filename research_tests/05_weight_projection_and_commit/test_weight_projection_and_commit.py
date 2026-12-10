"""Category 05: Bridge 5 — Weight Projection, Shadow/Active Bank & Atomic Commit Safety (`05_weight_projection_and_commit`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from common.paths import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.environments.decoder_in_loop import project_q78_weights_d3


@pytest.mark.contract
def test_q78_projection_bounds_and_saturation() -> None:
    th_extreme = np.full(21, 0.48, dtype=np.float64)
    q78 = project_q78_weights_d3(th_extreme[:9], th_extreme[9:], pair_weight_scale=1.5)
    assert q78.shape == (9,)
    assert int(np.min(q78)) >= 1
    assert int(np.max(q78)) <= 0x2000


@pytest.mark.integration
@pytest.mark.publication
def test_atomic_commit_checksum_audit_and_fallback_rejection(
    daemon_bin: Path, live_bridge_socket: Path, tmp_path: Path, repo_root: Path
) -> None:
    m_ok = tmp_path / "commit_ok.json"
    t_ok = tmp_path / "commit_ok_trace.jsonl"
    subprocess.run(
        [
            str(daemon_bin),
            "--backend",
            "sim",
            "--socket",
            str(live_bridge_socket),
            "--scenario",
            "correlated_pauli_events",
            "--controller-mode",
            "avid_r2d2",
            "--rounds",
            "1024",
            "--window",
            "256",
            "--seed",
            "2026",
            "--metrics-out",
            str(m_ok),
            "--trace-out",
            str(t_ok),
        ],
        cwd=str(repo_root),
        check=True,
        timeout=30,
    )
    rep = json.loads(m_ok.read_text(encoding="utf-8"))
    assert rep["epoch_commit_reconciled"] is True
    assert rep["commit_audit"]["commit_request_count"] == rep["commit_audit"]["commit_ack_count"]
    assert rep["commit_audit"]["active_bank_checksum_before"] != rep["commit_audit"]["active_bank_checksum_after"]

    rows = [json.loads(ln) for ln in t_ok.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r["commit_acked"] and r["checksum_before"] != r["checksum_after"] for r in rows)

    # Corrupt estimator epoch triggers fallback FSM and prevents invalid weight commit (S12)
    m_fb = tmp_path / "commit_fb.json"
    subprocess.run(
        [
            str(daemon_bin),
            "--backend",
            "sim",
            "--socket",
            str(live_bridge_socket),
            "--scenario",
            "fallback_safety_trigger",
            "--controller-mode",
            "avid_r2d2",
            "--rounds",
            "1024",
            "--window",
            "256",
            "--seed",
            "2026",
            "--metrics-out",
            str(m_fb),
        ],
        cwd=str(repo_root),
        check=True,
        timeout=30,
    )
    fb = json.loads(m_fb.read_text(encoding="utf-8"))
    assert fb["fallback_events"] >= 1
    assert fb["hal_rejected_transactions"] == 0
