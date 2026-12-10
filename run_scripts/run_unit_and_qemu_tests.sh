#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026
python3 tools/validate_architecture.py
python3 tools/validate_repository.py
python3 tools/verify_provenance.py
python3 tools/verify_requirements.py
cmake -S software -B software/build_native -DCMAKE_BUILD_TYPE=Release
cmake --build software/build_native -j"$(nproc 2>/dev/null || echo 4)"
./software/build_native/test_baseline_suite
export AVID_REQUIRE_ARM_GUEST=1 AVID_STRENGTH=1 AVID_DIAG=1 AVID_HELDOUT=1
bash emulator/qemu/build.sh
AVID_QEMU_ARCH=cortex-a9 bash emulator/qemu/run.sh --self-test
AVID_QEMU_ARCH=aarch64 bash emulator/qemu/run.sh --self-test
python3 -m pytest -q simulation/tests/ tests/
