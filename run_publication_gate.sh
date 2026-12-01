#!/usr/bin/env bash
# =============================================================================
# run_publication_gate.sh — Single-Command Clean End-to-End Publication Gate
#
# Usage:
#   bash run_publication_gate.sh [--clean] [--skip-qemu]
#
# Performs clean source/provenance validation, C++/RTL/QEMU builds, unit &
# regression tests, controlled scientific campaign (EXP-01..08), publication
# group suites & plots, and modular 00..13 acceptance gates. Exits non-zero on
# any failure.
# =============================================================================
set -euo pipefail

CLEAN_MODE=0
SKIP_QEMU=0
for arg in "$@"; do
  case "${arg}" in
    --clean) CLEAN_MODE=1 ;;
    --skip-qemu) SKIP_QEMU=1 ;;
    *)
      echo "[ERROR] Unknown argument: ${arg}" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "${REPO_ROOT}"

for extra_bin in "${HOME}/.local/bin" "${HOME}/.local/verilator/bin" "${HOME}/.local/avid-toolchains/usr/bin"; do
  if [[ -d "${extra_bin}" ]]; then
    export PATH="${extra_bin}:${PATH}"
  fi
done
export AVID_LAYERS_ROOT="${REPO_ROOT}"
export MPLCONFIGDIR="/tmp/mpl_cache"
mkdir -p "${MPLCONFIGDIR}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[FAIL] python3 not found" >&2
  exit 1
fi

echo "========================================================================"
echo " AVID PUBLICATION GATE"
echo " Repo Root : ${REPO_ROOT}"
echo " Git Head  : $(git rev-parse --short HEAD 2>/dev/null || echo non-git)"
echo " Clean     : ${CLEAN_MODE}"
echo "========================================================================"

if [[ "${CLEAN_MODE}" -eq 1 ]]; then
  echo "[Gate 0/8] Cleaning build and generated scientific result caches..."
  rm -rf software/build_native emulator/verilator/models emulator/verilator/obj_dir \
         emulator/qemu/images research_tests/build_rtl research_tests/results/bin
  rm -f research_tests/results/json/scientific_campaign_summary.json \
        research_tests/results/jsonl/scientific_campaign_trials.jsonl \
        research_tests/results/figures/fig_campaign_*.png \
        research_tests/results/json/group_*.json \
        research_tests/results/json/checklist_*.json
fi

echo "[Gate 1/8] Running repository, architecture, provenance, and requirement validators..."
python3 tools/validate_architecture.py
python3 tools/validate_repository.py
python3 tools/verify_provenance.py
python3 tools/verify_requirements.py

echo "[Gate 2/8] Building clean C++ software & running C++ baseline test suite..."
cmake -S software -B software/build_native -DCMAKE_BUILD_TYPE=Release
cmake --build software/build_native -j"$(nproc 2>/dev/null || echo 4)"
./software/build_native/test_baseline_suite

echo "[Gate 3/8] Building hardware/software bridge & standalone RTL models..."
bash emulator/verilator/build.sh
BRIDGE_SOCK="/tmp/avid_pub_gate_cosim_$$.sock"
rm -f "${BRIDGE_SOCK}"
./emulator/verilator/models/avid_cosim_bridge --socket "${BRIDGE_SOCK}" --max-clients 4 >/tmp/avid_pub_gate_bridge.log 2>&1 &
BRIDGE_PID=$!
cleanup_bridge() {
  if kill -0 "${BRIDGE_PID}" >/dev/null 2>&1; then
    kill "${BRIDGE_PID}" >/dev/null 2>&1 || true
    wait "${BRIDGE_PID}" >/dev/null 2>&1 || true
  fi
  rm -f "${BRIDGE_SOCK}"
}
trap cleanup_bridge EXIT
for _i in $(seq 1 50); do
  [[ -S "${BRIDGE_SOCK}" ]] && break
  sleep 0.05
done
./emulator/verilator/models/test_bridge_transactions "${BRIDGE_SOCK}"
cleanup_bridge
trap - EXIT

if [[ "${SKIP_QEMU}" -eq 0 ]]; then
  echo "[Gate 4/8] Building QEMU/x86_64 guest & controller binaries..."
  bash emulator/qemu/build.sh
else
  echo "[Gate 4/8] Skipping QEMU image build (--skip-qemu)."
  mkdir -p emulator/qemu/images
  cp -f software/build_native/avid_daemon emulator/qemu/images/avid_controller_daemon_x86_64
fi

echo "[Gate 5/8] Running Layer 1-5 baseline regression suite (pytest tests/)..."
python3 -m pytest -q tests/

echo "[Gate 6/8] Executing Controlled Scientific Campaign (EXP-01..08 + calibration sweep)..."
python3 research_tests/09_scientific_experiments/run_scientific_campaign.py

echo "[Gate 7/8] Executing Publication Group Suites (A, B, C, E, F, BM3/BM4) & 300-DPI plots..."
bash research_tests/run_research_tests.sh --rebuild-rtl

echo "[Gate 8/8] Running Modular End-to-End Publication Test Suite (00..13 + gate tests)..."
(cd research_tests && python3 -m pytest -q 00_contracts 01_stimulus_and_noise 02_v2_runtime_integration \
  03_adaptive_estimation 04_calibration 05_weight_projection_and_commit \
  06_hardware_software_bridge 07_rtl_safety_and_decoder 08_end_to_end \
  09_scientific_experiments 10_statistical_validation 11_performance_and_resources \
  12_reproducibility_and_provenance 13_publication_evidence tests)

echo "========================================================================"
echo " [PASS] ALL 8 PUBLICATION GATES PASSED CLEANLY"
echo " Campaign JSON : research_tests/results/json/scientific_campaign_summary.json"
echo " Trial JSONL   : research_tests/results/jsonl/scientific_campaign_trials.jsonl"
echo " Gate Report   : research_tests/results/AVID_Publication_Gate_Report.md"
echo "========================================================================"
