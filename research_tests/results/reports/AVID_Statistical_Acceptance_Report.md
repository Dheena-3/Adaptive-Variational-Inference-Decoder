# AVID S1-S8 Statistical Publication Acceptance Report

- **Source Git SHA:** `c0f4bc5c9a32ea074ca80c9c782d2404c8c6a670`
- **Confirmatory N per Condition:** `48` (post-freeze disjoint seeds `>= 50001`)
- **Prospective Min N for 90% SESOI Power (delta=0.008):** `24`

## Scientific Proposition Scorecard (P1-P7)

| Proposition | Verdict |
| :--- | :---: |
| `P1_adaptive_decoding_improves_ler` | **PASS** |
| `P2_adaptation_under_nonstationary_drift` | **PASS** |
| `P3_noise_estimation_accuracy_and_calibration` | **PASS** |
| `P4_robustness_under_correlated_and_misspecified_noise` | **PASS** |
| `P5_dual_timescale_non_interference` | **PASS** |
| `P6_value_over_v1_and_static_components` | **PASS** |
| `P7_statistical_sensitivity_and_replication` | **PASS** |

## S2 Confirmatory Efficacy & Multi-Method Sensitivity (`C0` vs `C2`)

| Regime | N | Mean ΔLER | Rel Red (%) | BCa 95% CI | Holm p | Sign-Flip p | GLMM p | LOO Reversals | Rep Batches (A/B) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| CONF_DRIFT | 48 | 0.02765 | +27.75% | [0.02415, 0.03111] | 0.000000 | 0.000100 | 0.000000 | 0 | PASS |
| CONF_CORR | 48 | 0.09176 | +60.85% | [0.08211, 0.09727] | 0.000000 | 0.000100 | 0.000000 | 0 | PASS |
| CONF_READOUT | 48 | 0.02513 | +19.19% | [0.02206, 0.02810] | 0.000000 | 0.000100 | 0.000000 | 0 | PASS |
| CONF_SWITCH | 48 | 0.01258 | +16.89% | [0.01070, 0.01447] | 0.000000 | 0.000100 | 0.000000 | 0 | PASS |
| CONF_PERIODIC | 48 | 0.02651 | +28.30% | [0.02393, 0.02899] | 0.000000 | 0.000100 | 0.000000 | 0 | PASS |
| CONF_HELDOUT_PAIRS | 48 | 0.09932 | +40.82% | [0.08748, 0.11226] | 0.000000 | 0.000100 | 0.000000 | 0 | PASS |

## S3 TOST Equivalence & Negative Controls

| Control | Margin δ | Mean Diff (T-C) | 90% CI | TOST p | Power | Status |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| TOST_STATIONARY | ±0.0040 | +0.00008 | [-0.00006, +0.00022] | 0.0000 | 1.000 | **equivalent** |
| TOST_ZERO_DRIFT | ±0.0040 | +0.00000 | [+0.00000, +0.00000] | 0.0000 | 1.000 | **equivalent** |
| TOST_NO_CALIBRATION | ±0.0050 | +0.00000 | [+0.00000, +0.00000] | 0.0000 | 1.000 | **equivalent** |
| TOST_POST_CONVERGENCE_STABILITY | ±0.0150 | -0.00319 | [-0.00760, +0.00121] | 0.0000 | 1.000 | **equivalent** |
| TOST_ADVERSE_HOT_SINGLE | ±0.0060 | +0.00037 | [+0.00006, +0.00067] | 0.0000 | 1.000 | **equivalent** |

## S4 Per-Parameter Identifiability, S5 Robustness & S6 Mechanism

- **S4 Identifiable Parameters (12/21, leverage >= 0.25):** RMSE = `0.00493`, Max |Bias| = `0.01532`, Mean 95% CI Coverage = `0.958`
- **S4 Gauge Nullspace Parameters (9/21, non-identifiable):** RMSE = `0.01576` *(explicitly non-identifiable per Jacobian nullity)*
- **S4 Shot-Level Logical Calibration:** Brier = `0.05270`, Cal-in-Large = `+0.01831`, Slope = `1.016`
- **S5 Worst-Case Cross-Matrix Degradation (Calibrated V2 vs Best Model):** `+0.00293`
- **S6 Temporal Mechanism (`abrupt_switch`):** Adapted burst epochs `5-6` p = `0.000018`, post-switch recovery gap = `0.01217`, stationary action switch rate/epoch = `0.375`
