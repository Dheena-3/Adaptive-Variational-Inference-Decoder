# Calibration-to-correction trace, frozen M2
Code: a8320734a57eb6d979ef089e8a1979dca318c69e (tag AVID_UNIFIED_RC_2026-12-18 = 23e2734) + logging-only patch (trace_logging.patch).
Checkpoint: checkpoints/v2/r2d2_v2_trained.bin, sha256 4ac023567ee12819a8a2ebf62587614c938853692fe8c801c1f50a8aa45da8da
Record path: the daemon's own lab_sl[16][2] table. The Python CalibrationRecord is NOT part of a832073.
calibration_id = cal_none is expected: --calibration-mode off disables the Bridge-4 pass; the labelled path is --calibration-labels/--calibration-rule.
Run: ./run_trace_cases.sh <repo> <out>   (hybrid_ab, 512 clean labels, label seed 100006000, run seed 6000, 4096 rounds, window 256)
Verify: python3 trace_tools.py compare base/X.metrics.json patched/X.metrics.json  -> IDENTICAL (only timing keys differ)
Report: python3 trace_tools.py report patched <scenario> <controller>
Limits: one seed per case; not a statistical result. Pair run: epochs 5, 8, 9 requested no commit (fallback FSM HOLD_LAST_GOOD, state 1).
