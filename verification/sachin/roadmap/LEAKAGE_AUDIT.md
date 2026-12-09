# G1 leakage and replay audit (read from code, 2 Dec 2026)

Code: Teraformer09/AVID_EPJ_Patches 3e75ef7 plus the analysis patches on branch sachin-roadmap-closure. Line numbers refer to the patched `software/src/inference/avid_daemon.cpp` unless stated. This is a code reading, not a dynamic taint test.

Question asked by the plan (21 Nov, Gate G1): can ground-truth faults or logical labels reach ordinary online decoding?

## Daemon: every use of truth

| Truth variable | Where | Use | Verdict |
|---|---|---|---|
| `err_z`, `err_x` (physical errors) | L1378-1399 | sampled from `true_theta`, then turned into syndromes `sx`, `sz` | generator, fine |
| `err_z`, `err_x` | L1425, L1447-1448 | `is_logical_*_error_d3(err, correction)` after decoding | offline scoring only |
| `true_theta_z/x` | L1298-1333 (per round) | drives the generator | generator, fine |
| `true_theta_z/x` | L1566-1567 | copied into the model in `b4_oracle` mode | by design: oracle baseline, must never be reported as a deployable controller |
| `true_theta_z` | L1679-1680 | orbit and 21-parameter RMSE metrics | metrics only |
| `true_theta` at round 0 | L1172 (unlabeled calibration, Tirtha) | simulates the calibration device: shots drawn from the scenario's own parameters, only syndromes used | allowed as a simulated device, but it means calibration data come from the evaluated regime |
| `true_theta` at round 0 + simulated logical labels | L1115-1145 (labeled calibration, Sachin's patch) | labeled shots on a separate RNG and seed (declared calibration split); output is only a per-syndrome veto mask | allowed by the plan's CalibrationRecord rule (separately scheduled labeled shots); never touches evaluation rounds |

What the controller sees: R2D2 `step_causal` (L1604-1619) receives syndrome histograms, the estimated theta, NLL, a burst score built from syndrome density, posterior variance and residual TVD. No truth variable is passed. The joint-DP estimator fits only `hist_x` / `hist_z`.

Verdict for ordinary online decoding in the daemon: no truth or logical label reaches the estimator, controller or decoder, except in the explicitly named `b4_oracle` mode.

## Replay path (`--stim-bin`): cannot score against truth
L1371: in replay, `err_z = decode_static_b0_z_d3(sx)`, the static decoder's own output, and `err_x = 0`. Consequences:
- Static failures are 0 by construction in replay.
- Any "logical error" counted in replay is disagreement with the static decoder, not a logical error.
- Replay metrics cannot support LER claims. A truth sidecar (the plan's TruthRecord) is needed for replay scoring.
In V1 the replay read truth from packet bits 32-49, which hold the sequence number in that dataset. Neither version scores replay against truth. Not yet confirmed with Tirtha.

## Tirtha's Python calibration path
`research_tests/09_scientific_experiments/run_scientific_campaign.py`:
- `_decode_trial_adaptive` uses `err_z_all` only in `count_logical_z_failures(ez_ep, corr)` after the correction is fixed; weights come from the previous epoch's posterior, which is built from syndromes only. No leakage found.
- Calibration stream is a separate stimulus (`seed + 900000`), syndromes only (`calibrate(cal_sx, cal_sz, ...)`).
- `_decode_trial_oracle` uses `bundle.truth[...].true_theta_z_21` (L191): oracle arm by design.
- `layer3/inference/calibration.py` rejects trial IDs on forbidden train/eval lists (L89-94), but the campaign does not pass those lists, so that guard is not exercised there.

## Limits of this audit
- Static reading only; no taint tracking or fuzzing.
- RTL and bridge code were not audited for truth access (they only receive syndromes over the socket protocol).
