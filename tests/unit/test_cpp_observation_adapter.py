"""Compile and exercise the C++ V2 observation adapter without a model checkpoint."""

from pathlib import Path
import subprocess


def test_cpp_observation_adapter(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    binary = tmp_path / "observation_adapter_test"
    subprocess.run(
        [
            "g++", "-std=c++17", "-Wall", "-I", str(root),
            str(root / "tests/unit/cpp_observation_adapter_test.cpp"),
            str(root / "deployment/cpp/observation_adapter.cpp"),
            "-o", str(binary),
        ],
        check=True,
        timeout=30,
    )
    subprocess.run([str(binary)], check=True, timeout=5)
