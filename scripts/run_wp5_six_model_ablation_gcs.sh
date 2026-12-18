#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -z "${CLOUD_SHELL:-}" && -z "${DEVSHELL_PROJECT_ID:-}" && "${AVID_DQ_EXECUTION_CONTEXT:-}" != "gcs" ]]; then
  echo "[WP5 ERROR] run_wp5_six_model_ablation_gcs.sh requires Google Cloud Shell (CLOUD_SHELL / DEVSHELL_PROJECT_ID / AVID_DQ_EXECUTION_CONTEXT=gcs)." >&2
  exit 1
fi

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export AVID_DQ_EXECUTION_CONTEXT="gcs"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

WP5_LOG_DIR="dataset/wp5_six_model_ablation/logs"
mkdir -p "${WP5_LOG_DIR}"
JUNIT_PATH="${WP5_LOG_DIR}/wp5_junit.xml"

python3 -m pip install -q --no-cache-dir pyarrow huggingface_hub
if ! python3 -c "import torch" 2>/dev/null; then
  python3 -m pip install -q --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
fi

# Pre-flight PyTorch architectural & gradient smoke check across all 6 candidate models
python3 - <<'PY'
import torch
from scripts.avid_dq.wp5_models import build_supervised_model, model_param_count_and_mb
from scripts.avid_dq.wp5_rl import DuelingDQNNet, R2D2PyTorchNet, torch_h, torch_h_inv

x = torch.randn(4, 26, 8, 3)
vm = torch.ones(4, 26, 8)
vm[:, 10:, :] = 0.0
rl = torch.ones(4, 26, 8, dtype=torch.long) * 2
mt = torch.zeros(4, 3)
for mid in ("mlp", "lstm", "st_transformer", "gnn"):
    m = build_supervised_model(mid, 26, 8, 3, 3, "google_d3", out_dim=1)
    y = m(x, vm, rl, mt)
    assert y.shape == (4, 1) and torch.isfinite(y).all()
    y.sum().backward()
    np_, smb = model_param_count_and_mb(m)
    assert np_ > 1000 and smb > 0.0

dqn = DuelingDQNNet(18, 6)
assert dqn(torch.randn(3, 18)).shape == (3, 6)
r2d2 = R2D2PyTorchNet(18, 64, 6)
q_seq, _ = r2d2.forward_seq(torch.randn(3, 10, 18))
assert q_seq.shape == (3, 10, 6)
z = torch.linspace(-10.0, 10.0, 21)
assert torch.allclose(torch_h_inv(torch_h(z)), z, atol=1e-4)
print("[WP5 PREFLIGHT] All 6 neural architectures passed shape, gradient, and h(z) checks.")
PY

python3 scripts/avid_dq/wp5_six_model_ablation.py
python3 -m pytest -v --junitxml="${JUNIT_PATH}" dataset/wp5_six_model_ablation/tests

python3 - <<'PY'
import json
import xml.etree.ElementTree as ET
from pathlib import Path

junit = Path("dataset/wp5_six_model_ablation/logs/wp5_junit.xml")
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
Path("dataset/wp5_six_model_ablation/logs/wp5_pytest_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
)
print(f"[WP5 PYTEST] {summary}")
assert summary["status"] == "PASS"
PY
