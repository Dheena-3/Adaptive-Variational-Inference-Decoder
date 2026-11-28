#!/usr/bin/env bash
# Clean-run check for the AVID repo (tools + build + tests).
# Usage (from anywhere):  bash clean_run_check.sh /path/to/repo_root
# repo_root = the folder that contains pytest.ini, firmware/ and simulation/.
# Writes a log to <repo_root>/clean_run_logs/ and prints a PASS/FAIL summary.

REPO="${1:-.}"
cd "$REPO" 2>/dev/null || { echo "Cannot cd to '$REPO'"; exit 2; }
REPO="$(pwd)"
mkdir -p clean_run_logs
LOG="clean_run_logs/clean_run_$(date +%Y%m%d_%H%M%S).log"
pass=0; fail=0; warn=0
ok()   { echo "  [ OK ]  $1"; pass=$((pass+1)); }
bad()  { echo "  [FAIL]  $1"; echo "          fix: $2"; fail=$((fail+1)); }
note() { echo "  [WARN]  $1"; warn=$((warn+1)); }

{
echo "AVID clean-run check   $(date)"
echo "repo root: $REPO"
echo

echo "1) Repo layout"
for f in pytest.ini firmware/rtl/decoder/bp_engine.sv firmware/rtl/decoder/check_node_minsum.sv \
         simulation/reference/noise_model/joint_dp_likelihood.py \
         simulation/reference/noise_model/logical_class_distribution.py; do
  [ -e "$f" ] && ok "$f" || bad "missing $f" "run this from the repo root (the folder with pytest.ini); check you are on the right branch"
done
[ -d tests/unit ] && ok "tests/unit/ exists" || bad "tests/unit/ missing" "mkdir -p tests/unit and copy the test files in"
for t in tests/unit/test_syndrome_ambiguity.py tests/unit/test_burst_sweeps.py; do
  [ -e "$t" ] && ok "$t" || note "$t not found (copy it into tests/unit/)"
done
echo

echo "2) Version control"
if command -v git >/dev/null && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  ok "branch: $(git rev-parse --abbrev-ref HEAD)   commit: $(git rev-parse --short HEAD)"
  dirty=$(git status --porcelain | wc -l)
  [ "$dirty" -eq 0 ] && ok "working tree clean" || note "$dirty uncommitted change(s) (normal before you commit today's work)"
else
  note "not a git repo or git missing: results cannot be tied to a commit hash"
fi
echo

echo "3) Toolchain"
command -v python3 >/dev/null && ok "$(python3 --version 2>&1)" || bad "python3 missing" "sudo apt-get install -y python3"
for m in numpy scipy matplotlib pytest; do
  v=$(python3 -c "import $m,sys;print($m.__version__)" 2>/dev/null) \
    && ok "python: $m $v" || bad "python module '$m' missing" "pip install $m   (add --break-system-packages if pip refuses, or use your venv)"
done
command -v g++ >/dev/null && ok "$(g++ --version | head -1)" || bad "g++ missing" "sudo apt-get install -y g++"
command -v verilator >/dev/null && ok "$(verilator --version)" || bad "verilator missing" "sudo apt-get install -y verilator"
echo

echo "4) Internet not required?"
if timeout 3 python3 -c "import socket;socket.create_connection(('pypi.org',443),2)" 2>/dev/null; then
  note "network is ON. For the offline test: turn Wi-Fi off and re-run this script; it must still pass"
else
  ok "network is OFF/unreachable, so this run is a true offline check"
fi
echo

echo "5) Run the tests (builds the Verilator harness on the way)"
if [ -d tests/unit ] && command -v python3 >/dev/null; then
  start=$(date +%s)
  python3 -m pytest tests/unit -q -p no:cacheprovider 2>&1 | tail -25
  rc=${PIPESTATUS[0]}
  echo "  pytest exit code: $rc   ($(( $(date +%s) - start )) s)"
  [ "$rc" -eq 0 ] && ok "pytest tests/unit passed" || bad "pytest failed (rc=$rc)" "read the failure above; skipped tests mean a tool is missing (see section 3)"
fi
echo

echo "SUMMARY: $pass ok, $warn warning(s), $fail failure(s)"
[ "$fail" -eq 0 ] && echo "RESULT: PASS (safe to start packaging)" || echo "RESULT: FAIL (fix the [FAIL] lines first)"
} 2>&1 | tee "$LOG"

echo; echo "log saved to: $REPO/$LOG"
grep -q "RESULT: PASS" "$LOG"
