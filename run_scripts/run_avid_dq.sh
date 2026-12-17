#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
python3 scripts/run_avid_dq_pipeline.py "$@"
python3 -m pytest -q dataset/main/tests dataset/wp1_covariance/tests dataset/wp2_benchmarking/tests dataset/wp3_complexity/tests
