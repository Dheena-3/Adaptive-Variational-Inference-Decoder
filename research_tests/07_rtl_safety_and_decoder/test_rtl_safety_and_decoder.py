"""Category 07: Bridge 7 — RTL Safety, Reset Recovery & Logical Error Accounting (`07_rtl_safety_and_decoder`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import pytest


@pytest.mark.rtl
@pytest.mark.publication
def test_rtl_equivalence_cycle_law_and_reset_recovery(
    bridge_bins: dict, tmp_path: Path, repo_root: Path
) -> None:
    csv_out = tmp_path / "rtl_matrix.csv"
    json_out = tmp_path / "rtl_summary.json"
    vcd_out = tmp_path / "rtl_tb.vcd"
    proc = subprocess.run(
        [
            str(bridge_bins["standalone_rtl_tb"]),
            "--csv",
            str(csv_out),
            "--json",
            str(json_out),
            "--vcd",
            str(vcd_out),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ref_mismatches=0" in proc.stdout

    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert rep["reference_equivalence_mismatches"] == 0
    assert rep["reset_verified"] is True
    assert rep["atomic_commit_verified"] is True

    rows = list(csv.DictReader(csv_out.open(encoding="utf-8")))
    assert len(rows) >= 5
    for r in rows:
        k = int(r["bp_iterations_K"])
        assert int(r["measured_bp_core_cycles"]) == 5 * k + 2


@pytest.mark.integration
def test_daemon_rtl_reset_recovery_and_ler_accounting(
    daemon_bin: Path, live_bridge_socket: Path, tmp_path: Path, repo_root: Path
) -> None:
    m_rst = tmp_path / "reset_rec.json"
    subprocess.run(
        [
            str(daemon_bin),
            "--backend",
            "sim",
            "--socket",
            str(live_bridge_socket),
            "--scenario",
            "reset_recovery",
            "--controller-mode",
            "avid_r2d2",
            "--rounds",
            "1024",
            "--window",
            "256",
            "--seed",
            "2026",
            "--metrics-out",
            str(m_rst),
        ],
        cwd=str(repo_root),
        check=True,
        timeout=30,
    )
    rep = json.loads(m_rst.read_text(encoding="utf-8"))
    assert rep["reset_cleared_commits"] >= 1
    assert rep["epoch_commit_reconciled"] is True
    assert rep["decoded_rtl_transactions"] == 1024
    assert rep["hal_syndrome_packets"] == 1024
    assert 0 <= rep["raw_avid_z_failures"] <= 1024
    assert 0 <= rep["raw_static_b0_failures"] <= 1024
