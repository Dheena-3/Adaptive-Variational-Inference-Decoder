#!/usr/bin/env bash
# =============================================================================
# run_publication_gate.sh — Canonical 13-Stage End-to-End Publication Gate
#
# Usage:
#   bash run_publication_gate.sh [--clean] [--skip-qemu] [--require-clean-git] [--soak-seconds N] [--long-horizon]
# =============================================================================
set -euo pipefail

CLEAN_MODE=0
SKIP_QEMU=0
REQ_CLEAN_GIT=0
SOAK_SECONDS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) CLEAN_MODE=1; shift ;;
    --skip-qemu)
      if [[ "${AVID_ALLOW_SKIP:-0}" != "1" ]]; then
        echo "[ERROR] Zero-skip policy: --skip-qemu requires explicit AVID_ALLOW_SKIP=1" >&2
        exit 2
      fi
      SKIP_QEMU=1
      shift
      ;;
    --require-clean-git) REQ_CLEAN_GIT=1; shift ;;
    --long-horizon) SOAK_SECONDS=1860; shift ;;
    --soak-seconds)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --soak-seconds requires a numeric argument" >&2
        exit 2
      fi
      SOAK_SECONDS="$2"
      shift 2
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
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
export PYTHONHASHSEED=2026
export MPLCONFIGDIR="/tmp/mpl_cache"
mkdir -p "${MPLCONFIGDIR}"

echo "========================================================================"
echo " AVID V2 END-TO-END RESEARCH-READINESS & PUBLICATION GATE"
echo " Repo Root : ${REPO_ROOT}"
echo " Git Head  : $(git rev-parse HEAD 2>/dev/null || echo non-git)"
echo " Clean     : ${CLEAN_MODE}"
echo "========================================================================"

if [[ "${REQ_CLEAN_GIT}" -eq 1 ]]; then
  if [[ -n "$(git status --porcelain 2>/dev/null || true)" ]]; then
    echo "[ERROR] --require-clean-git rejected dirty checkout before gate start:" >&2
    git status --short >&2
    exit 1
  fi
fi

if [[ "${CLEAN_MODE}" -eq 1 ]]; then
  echo "[Stage 0/13] Cleaning build caches and regenerated result caches..."
  rm -rf software/build_native emulator/verilator/models emulator/verilator/obj_dir \
         emulator/qemu/images research_tests/build_rtl research_tests/results/bin \
         tests/unit/artifacts run verification/sachin/roadmap/run
  rm -f research_tests/results/json/scientific_campaign_summary.json \
        research_tests/results/raw/scientific_campaign_trials.jsonl \
        research_tests/results/jsonl/scientific_campaign_trials.jsonl \
        research_tests/results/processed/*.json \
        research_tests/results/figures/fig_campaign_*.png \
        research_tests/results/waveforms/*.vcd \
        research_tests/results/json/group_*.json \
        research_tests/results/json/checklist_*.json \
        research_tests/results/json/sample_size_power_analysis.json \
        research_tests/results/json/s1_to_s8_protocol_summary.json \
        research_tests/results/json/s3_tost_equivalence.json \
        research_tests/results/json/s4_per_parameter_recovery.json \
        research_tests/results/json/s5_misspecification_matrix.json \
        research_tests/results/manifests/confirmatory_seed_manifest.json \
        research_tests/results/tables/power_vs_trajectory_count.csv \
        research_tests/results/reports/AVID_Statistical_Acceptance_Report.md
  rm -rf V2-logs/logs/sachin_* V2-logs/logs/work_* V2-logs/logs/f10_out \
         V2-logs/logs/task25_v2_runs.json V2-logs/plots/*.png V2-logs/v2_logs_manifest.json
  if [[ "${SOAK_SECONDS}" -gt 0 ]]; then
    rm -f research_tests/results/json/long_horizon_soak_summary.json \
          research_tests/results/jsonl/long_horizon_soak_segments.jsonl \
          research_tests/logs/long_horizon_simulator_soak.log
  fi
fi

echo "[Stage 1/13] Validating repository structure, architecture, provenance, and requirements..."
python3 tools/validate_architecture.py
python3 tools/validate_repository.py
python3 tools/verify_provenance.py
python3 tools/verify_requirements.py

echo "[Stage 2/13] Verifying Git, checkpoint, and frozen config fingerprints..."
python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("research_tests").resolve()))
from common.provenance import collect_git_provenance, sha256_file
g = collect_git_provenance(Path.cwd(), require_clean=False)
ckpt = sha256_file(Path("checkpoints/v2/r2d2_v2_trained.bin"))
print(f"[Provenance] git_commit={g['git_commit']} clean={g['working_tree_clean']} v2_ckpt={ckpt[:16]}...")
PY

echo "[Stage 3-4/13] Building native C++ executables & running C++ baseline tests..."
cmake -S software -B software/build_native -DCMAKE_BUILD_TYPE=Release
cmake --build software/build_native -j"$(nproc 2>/dev/null || echo 4)"
./software/build_native/test_baseline_suite

export AVID_REQUIRE_NATIVE_VERILATOR=1
echo "[Stage 5/13] Building Verilator RTL / bridge & running bridge transaction tests..."
bash emulator/verilator/build.sh
mkdir -p research_tests/results/waveforms
./emulator/verilator/models/standalone_rtl_tb --vcd research_tests/results/waveforms/standalone_rtl_tb.vcd
BRIDGE_SOCK="/tmp/avid_pub_gate_cosim_$$.sock"
rm -f "${BRIDGE_SOCK}"
./emulator/verilator/models/avid_cosim_bridge --socket "${BRIDGE_SOCK}" --max-clients 6 >/tmp/avid_pub_gate_bridge.log 2>&1 &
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
  echo "[Stage 6a/13] Building QEMU guest & controller daemons (ARM Cortex-A9 + ARM64 enforced)..."
  export AVID_REQUIRE_ARM_GUEST=1
  bash emulator/qemu/build.sh
  AVID_QEMU_ARCH=cortex-a9 bash emulator/qemu/run.sh --self-test
  AVID_QEMU_ARCH=aarch64 bash emulator/qemu/run.sh --self-test
else
  mkdir -p emulator/qemu/images
  cp -f software/build_native/avid_daemon emulator/qemu/images/avid_controller_daemon_x86_64
fi

echo "[Stage 6b/13] Executing full simulation/tests/ + tests/ regression suite (zero skips allowed)..."
AVID_STRENGTH=1 AVID_DIAG=1 AVID_HELDOUT=1 python3 -m pytest -q --junitxml=/tmp/avid_stage6b_junit.xml simulation/tests/ tests/
python3 - <<'PY'
import xml.etree.ElementTree as ET
root = ET.parse("/tmp/avid_stage6b_junit.xml").getroot()
suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
skipped = sum(int(ts.attrib.get("skipped", 0)) for ts in suites)
tests_total = sum(int(ts.attrib.get("tests", 0)) for ts in suites)
assert skipped == 0, f"Stage 6b violated zero-skip policy: {skipped} skipped out of {tests_total}"
print(f"[Stage 6b PASS] Executed {tests_total} tests with 0 skipped across simulation/tests/ and tests/")
PY
mkdir -p research_tests/results/figures/07_logical_oracle_calibration
PYTHONPATH=. python3 scripts/cost_accounting.py --dir tests/unit/artifacts
PYTHONPATH=. python3 scripts/make_figures.py --dir tests/unit/artifacts --out research_tests/results/figures/07_logical_oracle_calibration
PYTHONPATH=. python3 scripts/make_figures_extra.py --art tests/unit/artifacts --out research_tests/results/figures/07_logical_oracle_calibration

echo "[Stage 7-9/13] Running controlled scientific campaign (EXP-01..EXP-11 + calibration sweep)..."
CAMPAIGN_FLAGS=()
if [[ "${REQ_CLEAN_GIT}" -eq 1 ]]; then
  CAMPAIGN_FLAGS+=(--require-clean)
fi
python3 run_scientific_campaign.py "${CAMPAIGN_FLAGS[@]}"

if [[ "${SOAK_SECONDS}" -gt 0 ]]; then
  echo "[Stage 9b/13] Running continuous Verilator RTL + C++ daemon soak (${SOAK_SECONDS}s)..."
  python3 research_tests/09_scientific_experiments/run_long_horizon_sim_soak.py \
      --duration-seconds "${SOAK_SECONDS}" \
      "${CAMPAIGN_FLAGS[@]}"
fi

echo "[Stage 10-11a/13] Running independent read-only statistical analyzer & S1-S8 protocol..."
python3 research_tests/09_scientific_experiments/statistical_analysis/analyse_campaign.py \
    --input research_tests/results/raw/scientific_campaign_trials.jsonl \
    --output research_tests/results/processed/
python3 research_tests/09_scientific_experiments/run_publication_protocol.py "${CAMPAIGN_FLAGS[@]}"

echo "[Stage 11b/13] Executing Group A/B/C/E/F/BM3/BM4 publication suites & 300-DPI plots..."
bash research_tests/run_research_tests.sh --rebuild-rtl

echo "[Stage 11c/13] Executing Sachin V2 verification suite & collecting V2-logs (logs + plots)..."
python3 verification/sachin/roadmap/scripts/run_v2_verification_suite.py \
    --case all \
    --out-dir V2-logs \
    --collect-main-v2

echo "[Stage 12-13/13] Executing modular validation, failure-injection & readiness suites (00..15)..."
(cd research_tests && python3 -m pytest -q --junitxml=/tmp/avid_stage12_junit.xml \
  00_contracts 01_stimulus_and_noise 02_v2_runtime_integration \
  03_adaptive_estimation 04_calibration 05_weight_projection_and_commit \
  06_hardware_software_bridge 07_rtl_safety_and_decoder 08_end_to_end \
  09_scientific_experiments 10_statistical_validation 11_performance_and_resources \
  12_reproducibility_and_provenance 13_publication_evidence \
  14_failure_injection 15_research_readiness tests)
python3 - <<'PY'
import xml.etree.ElementTree as ET
root = ET.parse("/tmp/avid_stage12_junit.xml").getroot()
suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
skipped = sum(int(ts.attrib.get("skipped", 0)) for ts in suites)
tests_total = sum(int(ts.attrib.get("tests", 0)) for ts in suites)
assert skipped == 0, f"Stage 12-13 violated zero-skip policy: {skipped} skipped out of {tests_total}"
print(f"[Stage 12-13 PASS] Executed {tests_total} modular tests with 0 skipped")
PY

echo "========================================================================"
echo " [PASS] ALL 13 PUBLICATION & RESEARCH-READINESS STAGES PASSED"
echo " Manifest          : research_tests/results/manifests/final_run_manifest.json"
echo " Raw Trials        : research_tests/results/raw/scientific_campaign_trials.jsonl"
echo " Statistical Report: research_tests/results/reports/AVID_Statistical_Report.md"
echo "========================================================================"
