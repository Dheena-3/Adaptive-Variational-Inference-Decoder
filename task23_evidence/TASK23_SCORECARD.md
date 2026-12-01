# AVID Task 23 Evidence Scorecard

## Task
Check calibration output reaches Tirtha's weight update and Sachin can replay
the held-out case. Record split, calibration shot count, elapsed time and fallback.

## 1. Held-out replay

- Scenario: heldout_multi_pair_12_67
- Seed: 2026
- Rounds: 2048
- Window: 256
- R2D2 checkpoint loaded: true
- Direct replay exit status: 0
- L3-FLOW-015: PASS
- Static LER: 0.15674
- Adaptive LER: 0.08301
- LER reduction: 47.04%
- Fallback events: 0
- Final FSM state: 0 (NORMAL_ADAPTIVE)
- Adaptive epoch commits: 9
- Weight-bank commits: 10
- Epoch commit reconciled: true

Note: the metrics identify the syndrome source as deterministic_simulation_generator.
This is not evidence of a physical hardware measurement run.

## 2. Estimator/controller/weight path

- Fitted 21-D theta is passed to R2D2.
- L3-FLOW-005 checks bit-for-bit theta delivery.
- R2D2 supplies qubit gains, pair-weight scale, action and recalibration flag.
- Model probabilities and controller gains feed Q7.8 candidate-weight generation.
- Fallback FSM selects the candidate or fallback weights.
- Scheduler/HAL commits selected weights.

## 3. Recalibration action

- FAST_RECALIBRATE_K5 is action ID 4.
- Held-out action histogram: [0, 0, 1, 6, 2, 0].
- Action ID 4 was selected twice according to the histogram.
- Final action ID 3 is DAMPED_PRIOR_K4.
- The recalibration flag resets/replaces smoothed histograms.
- No separate shot-counted calibration routine or calibration output artifact
  has been identified.

## 4. Required provenance fields

| Required item | Evidence |
|---|---|
| Train/calibration/test split | NOT FOUND |
| Calibration shot count | NOT FOUND |
| Calibration elapsed time | NOT FOUND |
| Held-out replay | PASS |
| Calibration output reaching weight update | NOT ESTABLISHED |
| R2D2/controller influence on weight update | SOURCE PATH ESTABLISHED |
| Fallback during held-out replay | 0 events |
| Final FSM state | NORMAL_ADAPTIVE |

Do not substitute estimator timing for calibration timing.
Do not count Fisher confidence-interval Monte Carlo trials as deployment
calibration shots.

## 5. Evidence files

- heldout_replay.log
- heldout_direct_run.log
- heldout_metrics.json
- heldout_metrics_pretty.json
- training_provenance_search.txt
- r2d2_training_search.txt
- recalibration_to_weight_source.txt
- flow_005_r2d2_delivery.log

## 6. Conclusion

The held-out replay and adaptive weight-update path are demonstrated.
The R2D2 controller influences candidate weights and the fallback/commit
path completed without fallback events in the held-out run.

However, the requested calibration provenance is incomplete: the train,
calibration and test split, calibration shot count, calibration elapsed
time, and a distinct calibration output passed into the weight update
are not established by the available repository evidence.

Task 23 is therefore PARTIALLY VERIFIED, not fully verified.

## Additional verification — L3-FLOW-005

- Build target: `set3_solver_call_path`
- Build result: PASS
- CTest: `L3-FLOW-005`
- Fresh CTest result: PASS (1/1)
- Test executable: `build/layer3_standard/set3_pipeline_flow/set3_solver_call_path`
- Test duration: 0.01 sec
- Evidence log: `task23_evidence/flow_005_r2d2_delivery.log`
- What it verifies: fitted 21-parameter noise-model theta is passed to the R2D2 controller, with bit-for-bit equality checked by the test.
- Interpretation: controller input delivery is verified. This does not establish a separate calibration output, calibration-shot count, or calibration runtime.
