#!/usr/bin/env bash
set -euo pipefail

# Dual clean-clone G5 sealed-seed reproduction & hash-comparison runner
# Usage:
#   bash run_scripts/run_g5_dual_repro.sh --mode single --clone-dir DIR --out-dir OUT --frozen-commit SHA [--seed-base 8200] [--salt SALT]
#   bash run_scripts/run_g5_dual_repro.sh --mode compare --out-a OUT_A --out-b OUT_B --report-md OUT_MD --report-json OUT_JSON

MODE=""
CLONE_DIR=""
OUT_DIR=""
OUT_A=""
OUT_B=""
FROZEN_COMMIT=""
SEED_BASE="8200"
SALT="avid-2026-12-11-rc-prereg"
REPORT_MD="V2-logs/g5_dual_clone_repro.md"
REPORT_JSON="V2-logs/g5_dual_clone_hashes.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --clone-dir) CLONE_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --out-a) OUT_A="$2"; shift 2 ;;
    --out-b) OUT_B="$2"; shift 2 ;;
    --frozen-commit) FROZEN_COMMIT="$2"; shift 2 ;;
    --seed-base) SEED_BASE="$2"; shift 2 ;;
    --salt) SALT="$2"; shift 2 ;;
    --report-md) REPORT_MD="$2"; shift 2 ;;
    --report-json) REPORT_JSON="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026

if [[ "${MODE}" == "single" ]]; then
  if [[ -z "${CLONE_DIR}" || -z "${OUT_DIR}" || -z "${FROZEN_COMMIT}" ]]; then
    echo "single mode requires --clone-dir, --out-dir, --frozen-commit" >&2
    exit 2
  fi
  CLONE_DIR="$(cd -P -- "${CLONE_DIR}" && pwd -P)"
  mkdir -p "${OUT_DIR}"
  OUT_DIR="$(cd -P -- "${OUT_DIR}" && pwd -P)"

  cmake -S "${CLONE_DIR}/software" -B "${CLONE_DIR}/software/build_native" -DCMAKE_BUILD_TYPE=Release
  cmake --build "${CLONE_DIR}/software/build_native" -j4
  cmake -S "${CLONE_DIR}/emulator/bridge" -B "${CLONE_DIR}/emulator/bridge/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "${CLONE_DIR}/emulator/bridge/build" -j4
  (cd "${CLONE_DIR}" && AVID_REQUIRE_NATIVE_VERILATOR=1 bash emulator/verilator/build.sh)

  SEED_FILE="${OUT_DIR}/sealed_seeds.json"
  MANIFEST_FILE="${OUT_DIR}/manifest.json"
  MATRIX_DIR="${OUT_DIR}/matrix"
  rm -rf "${MATRIX_DIR}"

  COMMITMENT="$(python3 - "${SEED_BASE}" "${SALT}" "${SEED_FILE}" <<'PY'
import hashlib, json, sys
seed_base, salt, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3]
json.dump({"seed_base": seed_base, "salt": salt}, open(out_path, "w"), indent=2)
print(hashlib.sha256(f"{seed_base}:{salt}".encode()).hexdigest())
PY
)"

  python3 "${CLONE_DIR}/verification/sachin/roadmap/pipeline_tests/manifest.py" create \
    --repo "${CLONE_DIR}" \
    --frozen-commit "${FROZEN_COMMIT}" \
    --rtl-bridge "${CLONE_DIR}/emulator/verilator/models/avid_cosim_bridge" \
    --out "${MANIFEST_FILE}"

  python3 "${CLONE_DIR}/verification/sachin/roadmap/pipeline_tests/matrix.py" \
    --repo "${CLONE_DIR}" \
    --frozen-commit "${FROZEN_COMMIT}" \
    --out "${MATRIX_DIR}" \
    --seed-file "${SEED_FILE}" \
    --manifest "${MANIFEST_FILE}" \
    --commitment "${COMMITMENT}" \
    --expect fixed \
    --layer1-stim \
    --include-rtl \
    --rtl-bridge "${CLONE_DIR}/emulator/verilator/models/avid_cosim_bridge"

elif [[ "${MODE}" == "compare" ]]; then
  if [[ -z "${OUT_A}" || -z "${OUT_B}" ]]; then
    echo "compare mode requires --out-a and --out-b" >&2
    exit 2
  fi
  python3 - "${OUT_A}" "${OUT_B}" "${REPORT_MD}" "${REPORT_JSON}" <<'PY'
import hashlib, json, sys
from pathlib import Path

out_a, out_b = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
rep_md, rep_json = Path(sys.argv[3]), Path(sys.argv[4])
rep_md.parent.mkdir(parents=True, exist_ok=True)
rep_json.parent.mkdir(parents=True, exist_ok=True)

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

man_a = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
man_b = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
assert man_a["git_commit"] == man_b["git_commit"], "Git commits differ between clones"
assert man_a["git_tree"] == man_b["git_tree"], "Git trees differ between clones"
assert man_a["tracked_files"] == man_b["tracked_files"], "Tracked file hashes differ"

rows = []
all_match = True
for tid in ("T1", "T2", "T3", "T4", "T5"):
    pa = out_a / "matrix" / tid.lower() / "results.jsonl"
    pb = out_b / "matrix" / tid.lower() / "results.jsonl"
    va = (out_a / "matrix" / tid.lower() / "verdict.txt").read_text(encoding="utf-8")
    vb = (out_b / "matrix" / tid.lower() / "verdict.txt").read_text(encoding="utf-8")
    ha, hb = sha256(pa), sha256(pb)
    n_a = sum(1 for l in pa.read_text(encoding="utf-8").splitlines() if l.strip())
    n_b = sum(1 for l in pb.read_text(encoding="utf-8").splitlines() if l.strip())
    verdict_a = va.strip().splitlines()[-1].split("=>")[-1].strip()
    verdict_b = vb.strip().splitlines()[-1].split("=>")[-1].strip()
    same = (ha == hb) and (verdict_a == "PASS") and (verdict_b == "PASS")
    if not same:
        all_match = False
    rows.append({
        "test": tid,
        "records": n_a,
        "verdict_clone_a": verdict_a,
        "verdict_clone_b": verdict_b,
        "sha256_clone_a": ha,
        "sha256_clone_b": hb,
        "byte_identical": (ha == hb),
    })

summary = {
    "frozen_commit": man_a["git_commit"],
    "git_tree": man_a["git_tree"],
    "tracked_file_count": man_a["tracked_file_count"],
    "clone_a_dir": str(out_a),
    "clone_b_dir": str(out_b),
    "all_pass_and_byte_identical": all_match,
    "tests": rows,
}
rep_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

md_lines = [
    "# G5 Dual Clean-Clone Reproduction Report",
    "",
    f"- Frozen commit: `{man_a['git_commit']}`",
    f"- Git tree: `{man_a['git_tree']}`",
    f"- Tracked files verified identical: `{man_a['tracked_file_count']}`",
    f"- Overall G5 status: **{'PASS (5/5 byte-identical)' if all_match else 'FAIL'}**",
    "",
    "| Test | Records | Clone A Verdict | Clone B Verdict | SHA-256 Parity | SHA-256 Digest |",
    "|---|---:|---|---|---|---|",
]
for r in rows:
    md_lines.append(
        f"| {r['test']} | {r['records']} | {r['verdict_clone_a']} | {r['verdict_clone_b']} | "
        f"{'IDENTICAL' if r['byte_identical'] else 'MISMATCH'} | `{r['sha256_clone_a'][:16]}...` |"
    )
rep_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
print("\n".join(md_lines))
sys.exit(0 if all_match else 1)
PY
else
  echo "Unknown or missing --mode (expected single|compare)" >&2
  exit 2
fi
