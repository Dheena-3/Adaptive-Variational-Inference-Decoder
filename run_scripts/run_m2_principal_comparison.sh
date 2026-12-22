#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=2026
exec python3 "$(dirname "$0")/../scripts/run_m2_principal_comparison.py" "$@"
