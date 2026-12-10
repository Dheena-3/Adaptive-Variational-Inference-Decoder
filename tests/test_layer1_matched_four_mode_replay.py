"""Verify byte-identical Layer-1 0xAAEC0001 stimulus + .truth.u16 sidecar across all 4 daemon modes."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from simulation.stimulus.canonical_stream import export_stimulus_bundle, generate_canonical_stimulus

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_daemon_mode(
    daemon_bin: Path,
    bridge_bin: Path,
    tmp_path: Path,
    tag: str,
    scenario: str,
    controller_mode: str,
    stim_bin: Path,
    truth_u16: Path,
    rounds: int,
    extra_args: list[str],
) -> dict:
    sock_path = Path(f"/tmp/avid_l1_4mode_{os.getpid()}_{tag}.sock")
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
            "--stim-bin", str(stim_bin),
            "--truth-bin", str(truth_u16),
            "--rounds", str(rounds),
            "--window", "256",
            "--seed", "9102026",
            "--metrics-out", str(metrics_path),
        ] + extra_args
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, capture_output=True, text=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    finally:
        srv.kill()
        srv.wait()
        sock_path.unlink(missing_ok=True)


def test_layer1_byte_identical_four_modes(tmp_path: Path) -> None:
    daemon_bin = REPO_ROOT / "software" / "build_native" / "avid_daemon"
    bridge_bin = REPO_ROOT / "emulator" / "verilator" / "models" / "avid_cosim_bridge"
    assert daemon_bin.is_file(), f"Missing daemon binary: {daemon_bin}"
    assert bridge_bin.is_file(), f"Missing RTL bridge binary: {bridge_bin}"

    rounds = 2048
    modes = [
        ("static", "static", []),
        ("joint_dp_proj", "joint_dp_proj", []),
        ("avid_r2d2", "avid_r2d2", ["--controller-model-version", "2", "--calibration-mode", "off"]),
        (
            "calibrated",
            "avid_r2d2",
            [
                "--controller-model-version", "2",
                "--calibration-mode", "on",
                "--calibration-shots", "256",
                "--calibration-labels", "256",
                "--calibration-seed", "109102026",
            ],
        ),
    ]

    for fam, daemon_scen in (("hot_pair", "correlated_noise"), ("hot_single", "alias_single_hot_matched")):
        bundle = generate_canonical_stimulus(
            trial_id=f"l1_4mode_{fam}",
            seed=9102026,
            num_rounds=rounds,
            noise_family=fam,
            correlation_strength=0.08,
            hot_pair_idx=3,
            readout_flip_prob=0.0,
        )
        exp = export_stimulus_bundle(bundle, tmp_path / fam)
        stim_bin = Path(exp["bin"])
        truth_u16 = Path(exp["truth_u16"])
        manifest = json.loads(Path(exp["manifest"]).read_text(encoding="utf-8"))
        assert hashlib.sha256(stim_bin.read_bytes()).hexdigest() == bundle.binary_sha256
        assert hashlib.sha256(truth_u16.read_bytes()).hexdigest() == manifest["truth_u16_sha256"]

        truth_arr = np.frombuffer(truth_u16.read_bytes(), dtype="<u2")
        assert len(truth_arr) == rounds

        results = {}
        for mode_label, ctrl_mode, extra in modes:
            results[mode_label] = _run_daemon_mode(
                daemon_bin,
                bridge_bin,
                tmp_path,
                f"{fam}_{mode_label}",
                daemon_scen,
                ctrl_mode,
                stim_bin,
                truth_u16,
                rounds,
                extra,
            )

        # Verify stimulus files remained byte-identical across all 4 daemon invocations
        assert hashlib.sha256(stim_bin.read_bytes()).hexdigest() == bundle.binary_sha256
        assert hashlib.sha256(truth_u16.read_bytes()).hexdigest() == manifest["truth_u16_sha256"]

        static_refs = set()
        for mode_label, res in results.items():
            assert res["syndrome_source"] == "stim_binary_stream", f"{fam}/{mode_label}"
            assert res["scoring_source"] == "sidecar", f"{fam}/{mode_label}"
            assert res["stim_stream_header_detected"] is True
            assert res["decoded_rtl_transactions"] == rounds
            assert res["validator_seq_gaps"] == 0
            assert res["epoch_commit_reconciled"] is True
            static_refs.add(res["raw_static_b0_failures"])

        assert len(static_refs) == 1, f"All 4 modes must score identical raw static reference: {static_refs}"
        assert results["avid_r2d2"]["used_v2_controller"] is True
        assert results["calibrated"]["used_v2_controller"] is True
        assert results["calibrated"]["calibration"]["status"] == "success"
        assert results["calibrated"]["calibration"]["labels_used"] == 256
        if fam == "hot_pair":
            assert results["avid_r2d2"]["raw_avid_z_failures"] < results["static"]["raw_static_b0_failures"]
        else:
            assert results["calibrated"]["calibration"]["label_veto_mask"] != 0
