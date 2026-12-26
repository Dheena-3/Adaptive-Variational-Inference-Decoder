#!/bin/bash
# usage: run_trace_cases.sh <daemon_root> <out_dir> [flip]   e.g. run_trace_cases.sh ~/Codes/avid_m2_frozen ~/task2_out/patched
set -u
ROOT=$1; OUT=$2; FLIP=${3:-0.0}; mkdir -p "$OUT"; cd "$ROOT"
run_case () {
  sc=$1; ctl=$2
  sock="/tmp/avid_${sc}_${ctl}.sock"; rm -f "$sock"
  ./emulator/verilator/models/avid_cosim_bridge --socket "$sock" --max-clients 1 >/dev/null 2>&1 &
  B=$!
  for i in $(seq 1 250); do [ -S "$sock" ] && break; sleep 0.02; done
  ./software/build_native/avid_daemon --backend sim --socket "$sock" --scenario "$sc" \
    --controller-mode "$ctl" --controller-model-version 2 --calibration-mode off \
    --calibration-labels 512 --calibration-seed 100006000 --calibration-rule hybrid_ab \
    --calibration-label-flip "$FLIP" --rounds 4096 --window 256 --seed 6000 \
    --metrics-out "$OUT/${sc}_${ctl}.metrics.json" --trace-out "$OUT/${sc}_${ctl}.trace.jsonl" >/dev/null || { echo "FAILED: $sc $ctl"; kill $B; exit 1; }
  kill $B 2>/dev/null; wait $B 2>/dev/null || { echo "FAILED: $sc $ctl"; kill $B; exit 1; }
}
for sc in alias_single_hot_matched correlated_noise; do for ctl in joint_dp_proj avid_r2d2; do run_case $sc $ctl; done; done
ls -l "$OUT"
