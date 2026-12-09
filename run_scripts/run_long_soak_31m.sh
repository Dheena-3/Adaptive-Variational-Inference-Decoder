#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026
AVID_REQUIRE_LONG_SOAK=1 python3 research_tests/09_scientific_experiments/run_long_horizon_sim_soak.py --duration-seconds 1860 "$@"
