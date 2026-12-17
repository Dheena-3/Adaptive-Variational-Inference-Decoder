#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${HOME}/avid_dq_venv"

python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
python3 -m pip install --upgrade pip
python3 -m pip install numpy scipy pyyaml pytest matplotlib scikit-learn

echo "[setup_avid_dq_cloudshell] Environment ready in ${VENV_DIR}"
python3 -c "import numpy, scipy, yaml, pytest, matplotlib, sklearn; print('ALL_DEPS_OK')"
