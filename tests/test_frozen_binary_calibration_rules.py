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
            "--controller-mode", "avid_r2d2",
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

    # 1. Single-qubit matched aliases: uncalibrated pair projection harms LER; 256 labels under all 3 rules eliminate harm
    for sc in ("alias_single_hot_matched", "heldout_alias_single_08"):
        uncal_errs = []
        by_rule = {r: [] for r in rules}
        for s in seeds:
            m0 = _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"{sc}_off_{s}", sc, s, 0, "veto")
            uncal_errs.append(m0["logical_error_rate"])
            for r in rules:
                mr = _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"{sc}_{r}_{s}", sc, s, 256, r)
                assert mr["calibration"]["calibration_rule"] == r
                assert mr["calibration"]["labels_used"] == 256
                assert mr["used_v2_controller"] is True
                by_rule[r].append(mr["logical_error_rate"])

        uncal_mean = sum(uncal_errs) / len(uncal_errs)
        for r in rules:
            r_mean = sum(by_rule[r]) / len(by_rule[r])
            assert r_mean < 0.5 * uncal_mean, f"{sc} rule={r} failed to suppress alias harm: {r_mean:.4f} vs uncal {uncal_mean:.4f}"

    # 2. Pair crosstalk scenarios: 256 labels under veto / hybrid_a / hybrid_ab preserve pair adaptation advantage over static
    for sc in ("correlated_noise", "heldout_multi_pair_12_67"):
        for r in rules:
            static_lers = []
            avid_lers = []
            for s in seeds:
                mr = _run_daemon_rule(daemon_bin, bridge_bin, tmp_path, f"{sc}_{r}_{s}", sc, s, 256, r)
                assert mr["calibration"]["calibration_rule"] == r
                static_lers.append(mr["static_b0_logical_error_rate"])
                avid_lers.append(mr["logical_error_rate"])
            assert (sum(avid_lers) / len(avid_lers)) < 0.65 * (sum(static_lers) / len(static_lers)), (
                f"{sc} rule={r} lost pair gain: avid={avid_lers} vs static={static_lers}"
            )

    # 3. Invalid --calibration-rule must fail closed with exit code 2
    bad = subprocess.run(
        [str(daemon_bin), "--controller-mode", "static", "--calibration-rule", "unknown_rule"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2
