#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -z "${CLOUD_SHELL:-}" && -z "${DEVSHELL_PROJECT_ID:-}" && "${AVID_DQ_EXECUTION_CONTEXT:-}" != "gcs" ]]; then
  echo "[AVID-DQ ERROR] run_avid_dq_gcs.sh requires Google Cloud Shell (CLOUD_SHELL / DEVSHELL_PROJECT_ID / AVID_DQ_EXECUTION_CONTEXT=gcs)." >&2
  exit 1
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export AVID_DQ_EXECUTION_CONTEXT="gcs"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

DURATION_SECONDS="${AVID_DQ_DURATION_SECONDS:-1860}"
JUNIT_PATH="dataset/logs/avid_dq_junit.xml"
PYTEST_JSON="dataset/logs/pytest_summary.json"
mkdir -p dataset/logs dataset/manifests

python3 scripts/run_avid_dq_pipeline.py \
  --dataset-root dataset \
  --raw-root datasets/avid_dq_v1 \
  --duration-seconds "${DURATION_SECONDS}" \
  "$@"

python3 -m pytest -v \
  --junitxml="${JUNIT_PATH}" \
  dataset/main/tests \
  dataset/wp1_covariance/tests \
  dataset/wp2_benchmarking/tests \
  dataset/wp3_complexity/tests \
  tests/avid_dq

python3 - <<'PY'
import json
import xml.etree.ElementTree as ET
from pathlib import Path

junit = Path("dataset/logs/avid_dq_junit.xml")
root = ET.parse(junit).getroot()
suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
errors = sum(int(s.attrib.get("errors", 0)) for s in suites)

summary = {
    "status": "PASS" if (tests > 0 and skipped == 0 and failures == 0 and errors == 0) else "FAIL",
    "tests": tests,
    "skipped": skipped,
    "failures": failures,
    "errors": errors,
    "zero_skip_enforced": True,
    "junit_xml": str(junit),
}
Path("dataset/logs/pytest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
Path("dataset/manifests/TEST_EXECUTION_MANIFEST.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"[AVID-DQ PYTEST] tests={tests} skipped={skipped} failures={failures} errors={errors}")
assert tests > 0 and skipped == 0 and failures == 0 and errors == 0
PY
