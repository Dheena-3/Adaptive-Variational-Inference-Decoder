#!/usr/bin/env bash
# =============================================================================
# run_research_tests.sh — Master Publication-Gate & Checklist Execution Script
#
# Executes all Minimum Publication Gate suites (Groups A, B, C, E, F) +
# 14-Day Checklist sweeps (BM3 d=3->5 scaling, BM4 window/regret) on compiled
# C++17 R2D2 V2 and native Verilator SystemVerilog (`aa_qec_top.sv` + SVA),
# generates 6 publication-ready 300-DPI figures (.png + .pdf) and the audit
# report, and runs pytest verification.
#
# Portable across local workstation (`/home/tirtha/avid-validation/research_tests`)
# and Google Cloud Shell (`--package` creates `~/avid_research_results.tar.gz`).
# =============================================================================
set -euo pipefail

if [[ -d "${HOME}/.local/bin" ]]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi
if [[ -d "${HOME}/.local/verilator/bin" ]]; then
  export PATH="${HOME}/.local/verilator/bin:${PATH}"
fi
if [[ -d "${HOME}/.local/avid-toolchains/usr/bin" ]]; then
  export PATH="${HOME}/.local/avid-toolchains/usr/bin:${PATH}"
fi
export MPLCONFIGDIR="/tmp/mpl_cache"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "${MPLCONFIGDIR}"

REBUILD_RTL=0
PACKAGE_TAR=0
for arg in "$@"; do
  case "${arg}" in
    --rebuild-rtl) REBUILD_RTL=1 ;;
    --package) PACKAGE_TAR=1 ;;
  esac
done

canon_path() {
  if command -v readlink >/dev/null 2>&1; then
    readlink -f -- "$1" 2>/dev/null && return 0
  fi
  if [[ -d "$1" ]]; then
    (cd -P -- "$1" 2>/dev/null && pwd -P) && return 0
  fi
  printf '%s\n' "$1"
}

SCRIPT_DIR="$(cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "${SCRIPT_DIR}"

# Auto-detect or bootstrap sibling layer1..layer5 worktrees pinned to recorded README commits
REPO_URL="https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder.git"
declare -A BRANCH_MAP=(
  [layer1]="layer1-noise-stimulus"
  [layer2]="layer2-r2d2-training-deploy"
  [layer3]="layer3-slow-loop-software"
  [layer4]="layer4-cosim-bridge-emu"
  [layer5]="layer5-fpga-rtl-decoder"
  [research_tests]="research-publication-tests"
)
declare -A RECORDED_COMMIT_MAP=(
  [layer1]="809c359"
  [layer2]="f1cf5d5"
  [layer3]="b49d0ea"
  [layer4]="190b206"
  [layer5]="d3159f3"
  [research_tests]="a6f930b"
)

verify_or_clone_pinned() {
  local dir_path="$1"
  local key="$2"
  local br="${BRANCH_MAP[${key}]}"
  local exp_sha="${RECORDED_COMMIT_MAP[${key}]}"
  if [[ ! -d "${dir_path}" ]]; then
    git clone -q -b "${br}" --single-branch "${REPO_URL}" "${dir_path}"
    git -C "${dir_path}" checkout -q "${exp_sha}"
  fi
  if [[ ! -d "${dir_path}/.git" ]]; then
    echo "[FATAL] ${dir_path} (${key}) is not a git checkout matching recorded commit ${exp_sha}." >&2
    exit 2
  fi
  local act_full
  act_full="$(git -C "${dir_path}" rev-parse HEAD)"
  local exp_full
  exp_full="$(git -C "${dir_path}" rev-parse --verify "${exp_sha}^{commit}" 2>/dev/null || true)"
  if [[ -z "${exp_full}" || "${act_full}" != "${exp_full}" ]]; then
    echo "[FATAL] Checkout mismatch for '${key}' (${dir_path}): HEAD is ${act_full:0:7}, expected recorded commit ${exp_sha}." >&2
    exit 2
  fi
}

is_non_aliasing_root() {
  local cand="$1"
  local drv_l5="$2"
  local drv_rt="$3"
  local l5c rtc
  l5c="$(canon_path "${cand}/layer5")"
  rtc="$(canon_path "${cand}/research_tests")"
  [[ "${l5c}" != "${drv_l5}" && "${drv_l5}" != "${l5c}/"* && "${drv_rt}" != "${l5c}/"* && "${rtc}" != "${drv_rt}" && "${drv_rt}" != "${rtc}/"* && "${rtc}" != "${drv_l5}" && "${rtc}" != "${drv_l5}/"* ]]
}

pick_non_aliasing_root() {
  local drv_l5="$1"
  local drv_rt="$2"
  local cand
  for cand in "${HOME}/avid-e2e" "${HOME}/avid-e2e-pinned" "${HOME}/avid-e2e-workspace"; do
    if is_non_aliasing_root "${cand}" "${drv_l5}" "${drv_rt}"; then
      printf '%s\n' "${cand}"
      return 0
    fi
  done
  mktemp -d "${TMPDIR:-/tmp}/avid-e2e-pinned.XXXXXX"
}

PARENT_DIR="$(cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"
GRANDPARENT_DIR="$(cd -P -- "${PARENT_DIR}/.." && pwd -P)"
if [[ -d "${SCRIPT_DIR}/.git" && -d "${PARENT_DIR}/layer1" && -d "${PARENT_DIR}/layer2" && -d "${PARENT_DIR}/layer3" && -d "${PARENT_DIR}/layer5" && "$(canon_path "${PARENT_DIR}/research_tests")" == "${SCRIPT_DIR}" ]]; then
  export AVID_LAYERS_ROOT="${PARENT_DIR}"
elif [[ ! -d "${SCRIPT_DIR}/.git" && -d "${GRANDPARENT_DIR}/layer1" && -d "${GRANDPARENT_DIR}/layer2" && -d "${GRANDPARENT_DIR}/layer3" && -d "${GRANDPARENT_DIR}/layer5" ]] && is_non_aliasing_root "${GRANDPARENT_DIR}" "${PARENT_DIR}" "${SCRIPT_DIR}"; then
  export AVID_LAYERS_ROOT="${GRANDPARENT_DIR}"
elif [[ ! -d "${SCRIPT_DIR}/.git" ]]; then
  export AVID_LAYERS_ROOT="$(pick_non_aliasing_root "${PARENT_DIR}" "${SCRIPT_DIR}")"
else
  export AVID_LAYERS_ROOT="${HOME}/avid-e2e"
fi

mkdir -p "${AVID_LAYERS_ROOT}"

# Verify or clone ALL 5 pinned layer checkouts BEFORE dispatching to the pinned publication runner (a6f930b)
for req_layer in layer1 layer2 layer3 layer4 layer5; do
  verify_or_clone_pinned "${AVID_LAYERS_ROOT}/${req_layer}" "${req_layer}"
done

if [[ -d "${SCRIPT_DIR}/.git" ]]; then
  verify_or_clone_pinned "${SCRIPT_DIR}" "research_tests"
elif [[ -f "${PARENT_DIR}/firmware/rtl/top/aa_qec_top.sv" ]]; then
  # Embedded driver copy: keep it separate from pinned checkouts and dispatch to the pinned research_tests checkout
  verify_or_clone_pinned "${AVID_LAYERS_ROOT}/research_tests" "research_tests"
  if [[ -z "${AVID_RESEARCH_PINNED_DISPATCHED:-}" ]]; then
    export AVID_RESEARCH_PINNED_DISPATCHED=1
    exec bash "${AVID_LAYERS_ROOT}/research_tests/run_research_tests.sh" "$@"
  fi
  echo "[FATAL] Failed to dispatch from embedded driver copy to pinned research_tests (${RECORDED_COMMIT_MAP[research_tests]})." >&2
  exit 2
else
  echo "[FATAL] research_tests directory (${SCRIPT_DIR}) has no standalone git metadata (${RECORDED_COMMIT_MAP[research_tests]})." >&2
  exit 2
fi

if ! command -v verilator >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    echo "[Toolchain] Installing verilator + g++ via apt-get..."
    sudo apt-get update -qq && sudo apt-get install -y -qq verilator g++ python3-numpy python3-scipy python3-matplotlib python3-yaml python3-pytest
  fi
fi

if [[ "${REBUILD_RTL}" -eq 1 ]]; then
  rm -rf "${SCRIPT_DIR}/build_rtl"
fi

mkdir -p results/json results/plots results/waveforms logs
LOG_FILE="logs/research_publication_gate.log"

{
  echo "========================================================================"
  echo " AVID MINIMUM PUBLICATION GATE & 14-DAY CHECKLIST SUITE"
  echo " Layers Root : ${AVID_LAYERS_ROOT}"
  echo " Verilator   : $(verilator --version)"
  echo "========================================================================"

  echo "[1/3] Executing Groups A, B, C, E, F & Checklist BM3/BM4 in Parallel..."
  python3 suites/group_a_noise_validity.py > logs/group_a.log 2>&1 &
  PID_A=$!
  python3 suites/group_c_bayesian_sufficiency.py > logs/group_c.log 2>&1 &
  PID_C=$!
  python3 suites/group_e_f_system_and_rtl.py > logs/group_ef.log 2>&1 &
  PID_EF=$!
  python3 suites/group_b_adaptive_performance.py > logs/group_b.log 2>&1 &
  PID_B=$!

  FAIL_FLAG=0
  for p_entry in "${PID_A}:logs/group_a.log" "${PID_C}:logs/group_c.log" "${PID_EF}:logs/group_ef.log" "${PID_B}:logs/group_b.log"; do
    pid="${p_entry%%:*}"
    plog="${p_entry#*:}"
    if ! wait "${pid}"; then
      echo "[ERROR] Sub-suite failed (${plog}):"
      cat "${plog}"
      FAIL_FLAG=1
    else
      cat "${plog}"
    fi
  done
  if [[ "${FAIL_FLAG}" -ne 0 ]]; then
    exit 1
  fi

  echo "[2/3] Rendering 6 Publication-Ready 300-DPI Figures (.png + .pdf) & Audit Report..."
  python3 suites/generate_research_plots_and_report.py

  echo "[3/3] Executing Pytest Acceptance Gate Verification..."
  python3 -m pytest -v tests/test_publication_gate_suite.py

  if [[ "${PACKAGE_TAR}" -eq 1 ]]; then
    TAR_OUT="${HOME}/avid_research_results.tar.gz"
    tar -czf "${TAR_OUT}" -C "${SCRIPT_DIR}" results logs
    echo "[Packaged] Archive ready at: ${TAR_OUT}"
  fi

  echo "========================================================================"
  echo " [PASS] ALL PUBLICATION GATES & 300-DPI RESEARCH FIGURES VERIFIED"
  echo " Report : ${SCRIPT_DIR}/results/AVID_Publication_Gate_Report.md"
  echo " Plots  : ${SCRIPT_DIR}/results/plots/"
  echo "========================================================================"
} 2>&1 | tee "${LOG_FILE}"
