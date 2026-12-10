"""Validate calibration rules (veto / hybrid_a / hybrid_ab) on the frozen C++ binary + Verilator RTL."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_daemon_rule(
    daemon_bin: Path,
    bridge_bin: Path,
    tmp_path: Path,
    tag: str,
    scenario: str,
    controller_mode: str,
    seed: int,
    labels: int,
    rule: str,
    rounds: int = 4096,
) -> dict:
    sock_path = Path(f"/tmp/avid_calrule_{os.getpid()}_{tag}.sock")
    sock_path.unlink(missing_ok=True)
    metrics_path = tmp_path / f"{tag}.json"
    srv = subprocess.Popen(
        [str(bridge_bin), "--socket", str(sock_path), "--max-clients", "1"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            if sock_path.exists():
                break
            time.sleep(0.02)
        assert sock_path.exists(), f"Co-sim bridge socket missing: {sock_path}"
        cmd = [
            str(daemon_bin),
            "--backend", "sim",
            "--socket", str(sock_path),
            "--scenario", scenario,
            "--controller-mode", controller_mode,
            "--controller-model-version", "2",
            "--calibration-mode", "off",
            "--calibration-labels", str(labels),
            "--calibration-seed", str(100_000_000 + seed),
            "--calibration-rule", rule,
            "--rounds", str(rounds),
            "--window", "256",
            "--seed", str(seed),
            "--metrics-out", str(metrics_path),
        ]
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, capture_output=True, text=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    finally:
        srv.kill()
        srv.wait()
        sock_path.unlink(missing_ok=True)


def test_frozen_binary_calibration_rules_comparison(tmp_path: Path) -> None:
    daemon_bin = REPO_ROOT / "software" / "build_native" / "avid_daemon"
    bridge_bin = REPO_ROOT / "emulator" / "verilator" / "models" / "avid_cosim_bridge"
    assert daemon_bin.is_file(), f"Missing daemon binary: {daemon_bin}"
    assert bridge_bin.is_file(), f"Missing RTL bridge binary: {bridge_bin}"

    seeds = (6111, 6112, 6113, 6114)
    rules = ("veto", "hybrid_a", "hybrid_ab")

    # 1. On joint_dp_proj (N=256): all 3 rules eliminate single-alias harm and retain pair gain
    for sc in ("alias_single_hot_matched", "heldout_alias_single_08"):
        uncal = [
            _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"dp_{sc}_off_{s}", sc, "joint_dp_proj", s, 0, "veto")["logical_error_rate"]
            for s in seeds
        ]
        uncal_mean = sum(uncal) / len(uncal)
        for r in rules:
            lers = []
            for s in seeds:
                mr = _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"dp_{sc}_{r}_{s}", sc, "joint_dp_proj", s, 256, r)
                assert mr["calibration"]["calibration_rule"] == r
                assert mr["calibration"]["labels_used"] == 256
                lers.append(mr["logical_error_rate"])
            assert (sum(lers) / len(lers)) < 0.5 * uncal_mean, f"joint_dp_proj {sc} rule={r}: {lers}"

    # 2. On avid_r2d2 (V2 82-D, N=256): hybrid_ab combines Rule B's veto + Rule A's 32-state fit,
    #    suppressing single-alias harm strictly better than veto-only while beating veto on heldout pairs.
    for sc in ("alias_single_hot_matched", "heldout_alias_single_08"):
        uncal = []
        veto_only = []
        hybrid_ab = []
        for s in seeds:
            m0 = _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"v2_{sc}_off_{s}", sc, "avid_r2d2", s, 0, "veto")
            mv = _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"v2_{sc}_veto_{s}", sc, "avid_r2d2", s, 256, "veto")
            mh = _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"v2_{sc}_hab_{s}", sc, "avid_r2d2", s, 256, "hybrid_ab")
            assert mh["used_v2_controller"] is True
            assert mh["calibration"]["calibration_rule"] == "hybrid_ab"
            uncal.append(m0["logical_error_rate"])
            veto_only.append(mv["logical_error_rate"])
            hybrid_ab.append(mh["logical_error_rate"])
        assert (sum(hybrid_ab) / len(hybrid_ab)) < 0.5 * (sum(uncal) / len(uncal))
        assert (sum(hybrid_ab) / len(hybrid_ab)) < (sum(veto_only) / len(veto_only))

    for sc in ("correlated_noise", "heldout_multi_pair_12_67"):
        for cm in ("joint_dp_proj", "avid_r2d2"):
            for r in rules:
                static_lers, avid_lers = [], []
                for s in seeds:
                    mr = _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"{cm}_{sc}_{r}_{s}", sc, cm, s, 256, r)
                    assert mr["calibration"]["calibration_rule"] == r
                    static_lers.append(mr["static_b0_logical_error_rate"])
                    avid_lers.append(mr["logical_error_rate"])
                assert (sum(avid_lers) / len(avid_lers)) < 0.65 * (sum(static_lers) / len(static_lers))

    # 3. Invalid --calibration-rule must fail closed with exit code 2
    bad = subprocess.run(
        [str(daemon_bin), "--controller-mode", "static", "--calibration-rule", "unknown_rule"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2
