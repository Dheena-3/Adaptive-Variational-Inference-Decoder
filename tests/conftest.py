"""Pytest configuration ensuring repository root is on sys.path, sibling Layer 3 discovery works, and C++/RTL binaries are built when needed."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Discover sibling Layer 3 checkout (`../layer3` or `../avid-layer3`) when present
for sibling_name in ("layer3", "avid-layer3"):
    cand = REPO_ROOT.parent / sibling_name
    if (cand / "layer3" / "__init__.py").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))


@pytest.fixture(scope="session", autouse=True)
def ensure_compiled_binaries(request: pytest.FixtureRequest) -> None:
    """Build Verilator RTL/bridge models, C++ baseline suite, and daemon if missing and required."""
    needs_cpp = any(
        item.nodeid.endswith("tests/test_cpp_python_parity.py")
        or "/tests/test_cpp_python_parity.py::" in f"/{item.nodeid}"
        or "test_decoder_action_effect" in item.nodeid
        for item in request.session.items
    )
    if not needs_cpp:
        return
    required_bins = [
        REPO_ROOT / "emulator/verilator/models/standalone_rtl_tb",
        REPO_ROOT / "emulator/verilator/models/avid_cosim_bridge",
        REPO_ROOT / "emulator/verilator/models/test_bridge_transactions",
        REPO_ROOT / "emulator/qemu/images/avid_daemon_x86_64",
        REPO_ROOT / "software/build_native/test_baseline_suite",
    ]
    if any(not p.exists() for p in required_bins):
        subprocess.run(
            ["bash", str(REPO_ROOT / "scripts/build_all.sh")],
            cwd=str(REPO_ROOT),
            check=True,
        )
