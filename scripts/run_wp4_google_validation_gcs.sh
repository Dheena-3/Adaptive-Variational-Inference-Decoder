#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -z "${CLOUD_SHELL:-}" && -z "${DEVSHELL_PROJECT_ID:-}" && "${AVID_DQ_EXECUTION_CONTEXT:-}" != "gcs" ]]; then
  echo "[WP4 ERROR] run_wp4_google_validation_gcs.sh requires Google Cloud Shell (CLOUD_SHELL / DEVSHELL_PROJECT_ID / AVID_DQ_EXECUTION_CONTEXT=gcs)." >&2
  exit 1
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export AVID_DQ_EXECUTION_CONTEXT="gcs"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

WP4_LOG_DIR="dataset/wp4_google_external_validation/logs"
mkdir -p "${WP4_LOG_DIR}"
JUNIT_PATH="${WP4_LOG_DIR}/wp4_junit.xml"

python3 -m pip install -q pyarrow huggingface_hub
python3 scripts/avid_dq/wp4_google_validation.py
python3 -m pytest -v --junitxml="${JUNIT_PATH}" dataset/wp4_google_external_validation/tests

python3 - <<'PY'
import json
import xml.etree.ElementTree as ET
from pathlib import Path

junit = Path("dataset/wp4_google_external_validation/logs/wp4_junit.xml")
root = ET.parse(junit).getroot()
suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
t = sum(int(s.attrib.get("tests", 0)) for s in suites)
sk = sum(int(s.attrib.get("skipped", 0)) for s in suites)
f = sum(int(s.attrib.get("failures", 0)) for s in suites)
er = sum(int(s.attrib.get("errors", 0)) for s in suites)
summary = {
    "status": "PASS" if (t > 0 and sk == 0 and f == 0 and er == 0) else "FAIL",
    "tests": t,
    "skipped": sk,
    "failures": f,
    "errors": er,
    "zero_skip_enforced": True,
    "junit_xml": str(junit),
}
Path("dataset/wp4_google_external_validation/logs/wp4_pytest_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
)
print(f"[WP4 PYTEST] {summary}")
assert summary["status"] == "PASS"
PY
