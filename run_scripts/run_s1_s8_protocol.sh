#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026
python3 research_tests/09_scientific_experiments/run_publication_protocol.py "$@"
