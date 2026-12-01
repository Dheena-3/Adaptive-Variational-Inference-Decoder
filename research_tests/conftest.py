"""Shared pytest fixtures for AVID's publication validation suite (`research_tests/conftest.py`)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, Iterator
import uuid
import pytest

from common.paths import REPO_ROOT, RESEARCH_ROOT, layer_root


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def research_root() -> Path:
    return RESEARCH_ROOT


@pytest.fixture(scope="session")
def v2_checkpoint() -> Dict[str, Any]:
    l2 = layer_root("layer2")
    bin_path = l2 / "checkpoints" / "v2" / "r2d2_v2_trained.bin"
    json_path = l2 / "checkpoints" / "v2" / "r2d2_v2_trained.json"
    assert bin_path.is_file(), f"Missing V2 checkpoint binary: {bin_path}"
    assert json_path.is_file(), f"Missing V2 checkpoint metadata: {json_path}"
    fp = hashlib.sha256(bin_path.read_bytes()).hexdigest()
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    return {
        "bin_path": bin_path,
        "json_path": json_path,
        "fingerprint": fp,
        "meta": meta,
    }


@pytest.fixture(scope="session")
def v1_checkpoint() -> Dict[str, Any]:
    l2 = layer_root("layer2")
    bin_path = l2 / "checkpoints" / "r2d2_v1_trained.bin"
    assert bin_path.is_file(), f"Missing V1 checkpoint binary: {bin_path}"
    return {
        "bin_path": bin_path,
        "fingerprint": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
    }


@pytest.fixture(scope="session")
def daemon_bin(repo_root: Path) -> Path:
    for cand in (
        repo_root / "software" / "build_native" / "avid_daemon",
        repo_root / "emulator" / "qemu" / "images" / "avid_controller_daemon_x86_64",
    ):
        if cand.is_file():
            return cand
    pytest.fail("Compiled software/build_native/avid_daemon not found; build software first.")


@pytest.fixture(scope="session")
def cpp_parity_runner(repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    pre = repo_root / "research_tests" / "results" / "bin" / "cpp_layer2_parity_runner"
    if pre.is_file():
        return pre
    out_bin = tmp_path_factory.mktemp("l2_parity") / "cpp_layer2_parity_runner"
    l2 = layer_root("layer2")
    srcs = [
        l2 / "tests" / "parity" / "cpp_layer2_parity_runner.cpp",
        l2 / "deployment" / "cpp" / "model_loader.cpp",
        l2 / "deployment" / "cpp" / "r2d2_runtime.cpp",
        l2 / "deployment" / "cpp" / "observation_adapter.cpp",
    ]
    subprocess.run(
        ["g++", "-O2", "-std=c++17", f"-I{l2}", *[str(s) for s in srcs], "-o", str(out_bin), "-lm"],
        check=True,
    )
    return out_bin


@pytest.fixture(scope="session")
def bridge_bins(repo_root: Path) -> Dict[str, Path]:
    model_dir = layer_root("layer4") / "emulator" / "verilator" / "models"
    bridge = model_dir / "avid_cosim_bridge"
    standalone = model_dir / "standalone_rtl_tb"
    tx_test = model_dir / "test_bridge_transactions"
    assert bridge.is_file(), f"Missing bridge binary: {bridge}"
    assert standalone.is_file(), f"Missing standalone RTL binary: {standalone}"
    assert tx_test.is_file(), f"Missing bridge tx test binary: {tx_test}"
    return {"bridge": bridge, "standalone_rtl_tb": standalone, "test_bridge_transactions": tx_test}


@pytest.fixture()
def live_bridge_socket(
    tmp_path: Path, bridge_bins: Dict[str, Path], repo_root: Path
) -> Iterator[Path]:
    sock_path = Path(f"/tmp/avid_pub_{os.getpid()}_{uuid.uuid4().hex[:6]}.sock")
    sock_path.unlink(missing_ok=True)
    proc = subprocess.Popen(
        [str(bridge_bins["bridge"]), "--socket", str(sock_path), "--max-clients", "4"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(100):
            if sock_path.exists():
                break
            time.sleep(0.02)
        assert sock_path.exists(), "Co-simulation bridge socket did not initialize"
        yield sock_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        sock_path.unlink(missing_ok=True)
