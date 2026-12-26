# Calibration-to-correction trace on frozen M2

**Code:** `a8320734a57eb6d979ef089e8a1979dca318c69e` (inside tag `AVID_UNIFIED_RC_2026-12-18` = `23e2734`) plus a logging-only patch (`trace_logging.patch`, 55 added lines in `software/src/inference/avid_daemon.cpp`).
**Checkpoint:** `checkpoints/v2/r2d2_v2_trained.bin`, sha256 `4ac023567ee12819a8a2ebf62587614c938853692fe8c801c1f50a8aa45da8da`.
**Record path used by the runtime:** the daemon's own `lab_sl[16][2]` table. The Python `CalibrationRecord` label fields (9996b5d) and Layer-3 labeled fit (70f3bcc) are not in `a832073`.

## What was run
Cases: `alias_single_hot_matched` (single) and `correlated_noise` (pair); controllers `avid_r2d2` (packaged V2) and `joint_dp_proj`.
Settings: rule `hybrid_ab`, 512 clean labels, label seed 100006000, run seed 6000, 4096 rounds, window 256, `--calibration-mode off`, controller model version 2.
One seed per case. This is a trace, not a statistical result.

## Files
- `base/`: metrics and trace from the unpatched build.
- `patched/`: metrics and trace from the patched build, plus three side files per run: `*.calib.json` (labelled counts, rule, flip, seeds, veto mask), `*.weights.jsonl` (per epoch fitted theta, committed Q7.8 weights, hardware epoch, commit cycles), `*.rounds.jsonl` (per round syndromes, true error, RTL correction, static correction).
- `trace_single_r2d2.txt`, `trace_pair_r2d2.txt`: generated trace reports.

The `*.jsonl*` files and both trace reports are packed in `raw_trace.tar.gz`. To unpack them here, run `tar xzf raw_trace.tar.gz` inside this folder. `check_trace.sh` unpacks them into a temporary folder by itself.
- `trace_logging.patch`, `apply_trace_patch.py`, `run_trace_cases.sh`, `trace_tools.py`.

## Reproduce
```
python3 apply_trace_patch.py software/src/inference/avid_daemon.cpp
cmake --build software/build_native --target avid_daemon -j4
./run_trace_cases.sh <repo> <out>
python3 trace_tools.py compare base/X.metrics.json patched/X.metrics.json
python3 trace_tools.py report patched <scenario> avid_r2d2 --out trace.txt
```

## Evidence the patch is logging-only
`trace_tools.py compare` on all four cases: 172 keys each, identical except four timing keys (`calibration.label_elapsed_us`, `max_estimator_us`, `mean_estimator_us`, `slow_loop_cpu_utilization_10ms_pct`).

## Notes for readers
- `calibration_id = cal_none` is expected. `--calibration-mode off` disables only the separate Bridge-4 pass. The labelled path is switched on by `--calibration-labels` and `--calibration-rule`.
- Epochs without a commit (pair run: epochs 5, 8, 9) had `commit_requested = false` and `safety_state = 1`, which is `AVID_FSM_HOLD_LAST_GOOD`; the previous weights stayed active.
- The first rounds run at hardware epoch 1, before any labelled-fit commit, with the boot weights.
- The trace report's cross-checks (rounds-log failures equal the trace counters) pass for both cases.
