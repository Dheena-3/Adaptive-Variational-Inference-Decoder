#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026
export AVID_REQUIRE_NATIVE_VERILATOR=1
bash emulator/verilator/build.sh
mkdir -p research_tests/results/waveforms
./emulator/verilator/models/standalone_rtl_tb --vcd research_tests/results/waveforms/standalone_rtl_tb.vcd
bash emulator/verilator/run.sh
