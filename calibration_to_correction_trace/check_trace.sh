#!/bin/bash
# run from the repo root
set -e
t=calibration_to_correction_trace
for s in alias_single_hot_matched correlated_noise; do
  for c in joint_dp_proj avid_r2d2; do
    python3 $t/trace_tools.py compare $t/base/${s}_$c.metrics.json $t/patched/${s}_$c.metrics.json
  done
done
python3 $t/trace_tools.py report $t/patched alias_single_hot_matched avid_r2d2 --out /tmp/single.txt
python3 $t/trace_tools.py report $t/patched correlated_noise avid_r2d2 --out /tmp/pair.txt
diff /tmp/single.txt $t/trace_single_r2d2.txt
diff /tmp/pair.txt $t/trace_pair_r2d2.txt
echo "TRACE CHECK PASSED"
