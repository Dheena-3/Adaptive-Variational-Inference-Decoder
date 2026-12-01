# AVID Task 23 Evidence

## Held-out replay
- Test: L3-FLOW-015
- CTest result: PASS (1/1)
- Scenario: heldout_multi_pair_12_67
- Seed: 2026
- Rounds: 2048
- Window: 256
- Backend: physical_backend
- Controller: avid_r2d2
- Checkpoint loaded: true

## Runtime results
- Final FSM state: 0
- Fallback events: 0
- Adaptive epoch commits: 9
- Weight-bank commits: 10
- Epoch commit reconciled: true
- Static B0 LER: 0.15674
- AVID LER: 0.08301
- LER reduction: 47.04%
- Mean estimator time: 188.38 us
- Max estimator time: 277.48 us

## Calibration provenance
- Train/calibration/test split: NOT FOUND in searched repository files
- Calibration shot count: NOT FOUND
- Calibration elapsed time: NOT FOUND
- Calibration output-to-weight-update linkage: NOT YET PROVEN

## Interpretation
The held-out replay passed, loaded the trained R2D2 checkpoint,
completed adaptive commits, and recorded zero fallback events.
Estimator timing is not calibration timing. The replay does not
by itself establish calibration provenance or calibration-shot count.

## Source trace: controller to hardware weights
- R2D2 input: histogram data and fitted 21-D theta posterior.
- R2D2 outputs: qubit gains, pair-weight scale, action and recalibration flag.
- Weight source: effective probabilities from fitted X/Z noise models.
- Weight conversion: Q7.8 quantization and pair-projected LLR conversion.
- Controller influence: R2D2 qubit gains and pair-weight scale modify candidate weights.
- Safety: fallback FSM selects candidate or safe fallback weights.
- Commit: scheduler passes selected weights to HAL hardware commit.
- Separate calibration-output artifact: not identified.
- Recalibration flag: triggers histogram smoothing/refitting; no shot-counted calibration routine identified.
