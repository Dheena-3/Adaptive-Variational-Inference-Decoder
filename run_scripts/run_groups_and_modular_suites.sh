#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "${REPO_ROOT}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026
bash research_tests/run_research_tests.sh --rebuild-rtl
(cd research_tests && python3 -m pytest -q \
  00_contracts 01_stimulus_and_noise 02_v2_runtime_integration \
  03_adaptive_estimation 04_calibration 05_weight_projection_and_commit \
  06_hardware_software_bridge 07_rtl_safety_and_decoder 08_end_to_end \
  09_scientific_experiments 10_statistical_validation 11_performance_and_resources \
  12_reproducibility_and_provenance 13_publication_evidence \
  14_failure_injection 15_research_readiness tests)
