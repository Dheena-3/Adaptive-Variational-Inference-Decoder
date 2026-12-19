# AVID V3 — End-to-End Evidence, Verification & Revision Audit Report

**Branch:** `AVID_EPJ_Patches` | **HEAD (CI 5/5 green):** [`aac3c11`](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/commit/aac3c11) | **Report Bundle Commit:** `b09534c` | **Dec 18 RC:** [`AVID_UNIFIED_RC_2026-12-18`](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/tree/AVID_UNIFIED_RC_2026-12-18) (`23e2734`) | **Dec 11 RC:** [`AVID_UNIFIED_RC_2026-12-11`](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/tree/AVID_UNIFIED_RC_2026-12-11) (`dbe08b9`, campaign `818db2c`) | **Date:** 19 December 2026

> **Evidence Boundary:** All AVID closed-loop and RTL timing results are simulation/co-simulation only (no physical FPGA board or post-route timing). External WP4/WP5 Track A evaluations use public Google Sycamore experimental shots ([`Bauxitiego/surface-code-syndromes`](https://huggingface.co/datasets/Bauxitiego/surface-code-syndromes)).

**Green CI @ `aac3c11` (5/5, 0 skips):** `50429540800` (Reproducibility & Provenance Check) · `50429540967` (AVID CI Suite) · `50429540836` (AVID-DQ Pipeline & Statistical Tests) · `50429540823` (RTL Verilator Regression) · `50429540770` (Software & Mathematical Unit Tests).

---

## Pending Work Queue (Parallel Commit Plan)

| ID | Pending Item | Target Files | Commit Scope | Status |
| :--- | :--- | :--- | :--- | :--- |
| **P-01** | Add `--project-pairs` / `--no-project-pairs` flag (default `true`) + per-window diagnostic logging | `noise_model.{h,cpp}`, `avid_daemon.cpp` | `04f5283` | DONE |
| **P-02** | 1-stream replay check + **180 paired trials** (30 seeds × 6 scenarios, `d=3, W=256, 4096` rounds, no labels, delay 0, 5,000× bootstrap CI) | `scripts/run_v3_project_pairs_ablation.py`, `data/project_pairs_180trials.csv` | `5fb309c` | DONE |
| **P-03** | Archive verified `s6_epoch_and_window_summary.csv` & `d5_25qubits_comparison.csv` + finalized V3 report bundle | `reports/v3_evidence_report/` | `b09534c` | DONE |
| **CI-fix** | Remove `@pytest.mark.skipif` & add Verilator CI bridge path lookup | `tests/unit/test_project_pairs_flag.py` | `aac3c11` | DONE |
| **P-04** | Manuscript wording fixes 03–08 (512-shot +0.11 pp, Eq. 2 sign, Prop. 1 distribution wording, Wilson 11.35% line, tie-break disclosure, 2-sentence `d=5` proof) | Manuscript LaTeX source | external | EXTERNAL |
| **P-05** | Upgrade `pytest` pin in `dependencies/Dockerfile` (`7.4.4` → `>=8.0.0`) | `dependencies/Dockerfile`, `dependencies/requirements-dev.txt` | `bd00467` | DONE |
| **P-06** | Add rounding tolerance `1e-6` on S4 `0.25` leverage threshold (11 strictly identifiable, 8 borderline, 2 nullspace) | `statistical_publication_protocol.yaml`, `run_publication_protocol.py` | `ef97088` | DONE |
| **P-07** | Narrow T5 I2/I5 labels in `t5_commit_invariants_rtl.py` | `verification/sachin/roadmap/pipeline_tests/t5_commit_invariants_rtl.py` | `6952e68` | DONE |
| **P-08** | Physical FPGA Vivado synthesis/post-route timing closure & closed-loop `d=5` prototype | Hardware board lab | deferred | OUT OF SCOPE |
| **H-d5** | Reproducible `d=5` 25-qubit scan script, CSV, and unit test | `scripts/reproduce_d5_25qubits.py`, `tests/unit/test_d5_25qubits_comparison.py` | `bc5a36b` | DONE |

---

## 1. Architecture & Verified Projection Bypass

![Figure 1: AVID dual-timescale architecture and verified V3 projection-bypass switch](figures/fig_v3_architecture_project_pairs.png)

### Table 3 — Mode B (`project_pairs=false`) vs Mode D (`project_pairs=true`), 180 Paired Trials (VERIFIED — `04f5283` / `5fb309c`)

**1-stream replay parity gate (`correlated_noise`, seed `124815`, 4,096 rounds, `W=256`):** `max|Δθ| = 0.0`, `base_match = true`, `b_base_eq_final = true`, `14` commits in both modes, `0` edits in Mode B (`8.765%` LER) vs `41` edits in Mode D (`4.834%` LER; static `9.448%`).

| Scenario | N | B LER (%) | D LER (%) | D − B (pp) | 95% CI (pp) | Edits B/D | Status |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Hot pair** (`correlated_noise`) | 30 | 8.636% | 4.459% | **-4.177** | [-4.358, -4.001] | 0.0/35.1 | PASS |
| **Held-out pairs** (`heldout_multi_pair_12_67`) | 30 | 15.472% | 6.951% | **-8.521** | [-8.923, -8.085] | 0.0/78.4 | PASS |
| **Matched single** (`alias_single_hot_matched`) | 30 | 3.409% | 9.859% | **+6.450** | [+6.207, +6.686] | 0.0/36.2 | PASS |
| **Held-out single** (`heldout_alias_single_08`) | 30 | 4.744% | 15.243% | **+10.498** | [+10.260, +10.715] | 0.0/77.0 | PASS |
| **Slow drift** (`slowly_drifting_noise`) | 30 | 6.291% | 4.104% | **-2.187** | [-2.382, -1.995] | 0.0/31.0 | PASS |
| **Stationary** (`stationary_noise`) | 30 | 2.512% | 2.606% | **+0.094** | [+0.052, +0.153] | 0.0/4.8 | PASS |

![Figure 2: Mode B vs Mode D 180-trial ablation](figures/fig_v3_project_pairs_ablation.png)

---

## 2. V3 Fix 02 — S6 Abrupt-Switch Window Verification (VERIFIED)

![Figure 3: S6 abrupt-switch epoch-by-epoch LER and window averages](figures/fig_v3_s6_burst_windows.png)

| Epoch (1-based) | Rounds (0-based) | C0 Static (%) | C2 Adaptive (%) | Δ (C2 − C0) |
| :--- | :---: | ---: | ---: | ---: |
| Epoch 1 | `0-255` | 3.158% | 3.158% | +0.000 pp |
| Epoch 2 | `256-511` | 3.174% | 3.174% | +0.000 pp |
| Epoch 3 | `512-767` | 3.597% | 3.597% | +0.000 pp |
| Epoch 4 | `768-1023` | 3.011% | 3.011% | +0.000 pp |
| Epoch 5 | `1024-1279` | 16.423% | 16.423% | +0.000 pp |
| Epoch 6 | `1280-1535` | 16.602% | 7.617% | -8.984 pp |
| Epoch 7 | `1536-1791` | 16.960% | 5.339% | -11.621 pp |
| Epoch 8 | `1792-2047` | 3.564% | 5.127% | +1.562 pp |
| Epoch 9 | `2048-2303` | 3.223% | 4.492% | +1.270 pp |
| Epoch 10 | `2304-2559` | 3.255% | 4.411% | +1.156 pp |

| Window | Epochs | Rounds (0-based) | C0 Static (%) | C2 Adaptive (%) | Diff (pp) |
| :--- | :---: | :---: | ---: | ---: | ---: |
| **Entire burst** | 5-7 | `1024-1791` | 16.661% | 9.793% | -6.868 pp |
| **After first window** | 6-7 | `1280-1791` | 16.781% | 6.478% | -10.303 pp |
| **Recovery (all 3)** | 8-10 | `1792-2559` | 3.347% | 4.677% | +1.329 pp |
| **Recovery (last 2)** | 9-10 | `2048-2559` | 3.239% | 4.451% | +1.213 pp |
| **Final epoch only** | 10 | `2304-2559` | 3.255% | 4.411% | +1.156 pp |

---

## 3. V3 Fix 03 — Distance-5 (`[[25,1,5]]`) 25 Hot-Qubit Comparison (VERIFIED)

![Figure 3: Distance-5 25 hot-qubit scan](figures/fig_v3_d5_25qubits.png)

| q | (r,c) | S (%) | P λ=0 (%) | O (%) | 100(P−S)/S (λ=0) | 100(P−S)/S (λ=0.005) | Optimal Gain 100(S−O)/S | Recovery (λ=0) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | (0,0) | 1.0682 | 1.1117 | 0.9961 | +4.0658% | +0.3500% | +6.7522% | -0.602 |
| 1 | (0,1) | 1.0192 | 1.0208 | 0.9433 | +0.1558% | +0.1498% | +7.4402% | -0.021 |
| 2 | (0,2) | 0.9880 | 0.9885 | 0.9780 | +0.0495% | +0.0434% | +1.0118% | -0.049 |
| 3 | (0,3) | 0.9835 | 0.9853 | 0.9451 | +0.1908% | +0.2068% | +3.9038% | -0.049 |
| 4 | (0,4) | 1.1261 | 1.1295 | 1.0384 | +0.2999% | +0.3142% | +7.7878% | -0.039 |
| 5 | (1,0) | 1.1623 | 1.1687 | 1.0512 | +0.5486% | +0.2761% | +9.5613% | -0.057 |
| 6 | (1,1) | 1.0357 | 1.0347 | 0.9902 | -0.0980% | +0.1319% | +4.3962% | +0.022 |
| 7 | (1,2) | 1.0185 | 1.0203 | 1.0044 | +0.1802% | +0.1725% | +1.3812% | -0.130 |
| 8 | (1,3) | 1.0503 | 1.0497 | 0.9871 | -0.0570% | -0.0641% | +6.0185% | +0.009 |
| 9 | (1,4) | 1.1261 | 1.1295 | 1.0384 | +0.2999% | +0.3142% | +7.7878% | -0.039 |
| 10 | (2,0) | 1.1623 | 1.1687 | 1.0512 | +0.5486% | +0.2761% | +9.5613% | -0.057 |
| 11 | (2,1) | 1.0551 | 1.0521 | 0.9883 | -0.2814% | -0.1796% | +6.3285% | +0.044 |
| 12 | (2,2) | 1.0617 | 1.0653 | 1.0111 | +0.3394% | +0.1572% | +4.7693% | -0.071 |
| 13 | (2,3) | 1.0551 | 1.0521 | 0.9883 | -0.2814% | -0.1796% | +6.3285% | +0.044 |
| 14 | (2,4) | 1.1623 | 1.1687 | 1.0512 | +0.5486% | +0.2761% | +9.5613% | -0.057 |
| 15 | (3,0) | 1.1261 | 1.1295 | 1.0384 | +0.2999% | +0.3142% | +7.7878% | -0.039 |
| 16 | (3,1) | 1.0503 | 1.0497 | 0.9871 | -0.0570% | -0.0641% | +6.0185% | +0.009 |
| 17 | (3,2) | 1.0185 | 1.0203 | 1.0044 | +0.1802% | +0.1725% | +1.3812% | -0.130 |
| 18 | (3,3) | 1.0357 | 1.0347 | 0.9902 | -0.0980% | +0.1319% | +4.3962% | +0.022 |
| 19 | (3,4) | 1.1623 | 1.1687 | 1.0512 | +0.5486% | +0.2761% | +9.5613% | -0.057 |
| 20 | (4,0) | 1.1261 | 1.1295 | 1.0384 | +0.2999% | +0.3142% | +7.7878% | -0.039 |
| 21 | (4,1) | 0.9835 | 0.9853 | 0.9451 | +0.1908% | +0.2068% | +3.9038% | -0.049 |
| 22 | (4,2) | 0.9880 | 0.9885 | 0.9780 | +0.0495% | +0.0434% | +1.0118% | -0.049 |
| 23 | (4,3) | 1.0192 | 1.0208 | 0.9433 | +0.1558% | +0.1498% | +7.4402% | -0.021 |
| 24 | (4,4) | 1.0682 | 1.1117 | 0.9961 | +4.0658% | +0.3500% | +6.7522% | -0.602 |

![Figure 4: Archived distance-5 recovery figure](figures/fig_d5_archived.png)

---

## 4. Statistical Publication Protocol (S1–S8) & Acceptance Evidence

| Regime | N | C0 LER | C2 LER | Rel. Red. | BCa 95% CI (abs) | Holm p | Status |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :---: |
| Correlated pair (`CONF_CORR`) | 48 | 15.08% | 5.90% | 60.8% | [8.21, 9.73] pp | 9.67e-09 | PASS |
| Held-out pairs (`CONF_HELDOUT_PAIRS`) | 48 | 24.33% | 14.40% | 40.8% | [8.75, 11.23] pp | 9.67e-09 | PASS |
| Gradual drift (`CONF_DRIFT`) | 48 | 9.96% | 7.20% | 27.8% | [2.41, 3.11] pp | 9.67e-09 | PASS |
| Periodic drift (`CONF_PERIODIC`) | 48 | 9.37% | 6.72% | 28.3% | [2.39, 2.90] pp | 9.67e-09 | PASS |
| Noisy readout (`CONF_READOUT`) | 48 | 13.09% | 10.58% | 19.2% | [2.21, 2.81] pp | 9.67e-09 | PASS |
| Abrupt switch (`CONF_SWITCH`) | 48 | 7.45% | 6.19% | 16.9% | [1.07, 1.45] pp | 9.67e-09 | PASS |

| Control Test | N | Margin (±Δ) | Mean Diff (T − C) | TOST p | Result |
| :--- | :---: | :---: | ---: | ---: | :---: |
| `TOST_STATIONARY` | 48 | ±0.40 pp | +0.008 pp | 5.93e-42 | EQUIVALENT |
| `TOST_ZERO_DRIFT` | 48 | ±0.40 pp | +0.000 pp | 0.00e+00 | EQUIVALENT |
| `TOST_NO_CALIBRATION` | 48 | ±0.50 pp | +0.000 pp | 0.00e+00 | EQUIVALENT |
| `TOST_POST_CONVERGENCE_STABILITY` | 48 | ±1.50 pp | -0.319 pp | 2.24e-05 | EQUIVALENT |
| `TOST_ADVERSE_HOT_SINGLE` | 48 | ±0.60 pp | +0.037 pp | 2.37e-33 | EQUIVALENT |

![Figure 5: Group B adaptive performance](figures/fig02_groupB_adaptive_performance_and_cis.png)
![Figure 6: Group C Bayesian sufficiency](figures/fig03_groupC_bayesian_sufficiency_and_temporal_svd.png)
![Figure 7: Group E RTL correctness and dual-loop isolation](figures/fig04_groupE_rtl_correctness_and_dualloop_isolation.png)
![Figure 8: Group F full-system closed loop](figures/fig05_groupF_full_system_closedloop_and_timescales.png)
![Figure 9: S1 power and S2 sensitivity](figures/fig07_s1_power_and_s2_sensitivity.png)
![Figure 10: S4 parameter recovery and S5 misspecification](figures/fig08_s4_parameter_recovery_and_s5_matrix.png)
![Figure 11: RC-12-11 calibration rules](figures/rc11_fig_calibration_rules.png)
![Figure 12: RC-12-11 burst delay](figures/rc11_fig_burst_delay.png)
![Figure 13: RC-12-11 dropout pair](figures/rc11_fig_dropout_pair.png)

---

## 5. AVID-DQ (WP1–WP3), Google Sycamore (WP4) & Six-Model Ablation (WP5)

![Figure 14: WP1 FIM spectrum and VIF](figures/wp1_fim_spectrum_and_vif.png)
![Figure 15: WP2 Bayes floor vs empirical](figures/wp2_bayes_floor_vs_empirical.png)
![Figure 16: WP3 learning curve](figures/wp3_learning_curve.png)
![Figure 17: WP4 T4 decoder LER comparison](figures/fig_wp4_t4_decoder_ler_comparison.png)
![Figure 18: WP5 Track A Google d=3](figures/fig_wp5_track_a_google_ler_and_calibration.png)
![Figure 19: WP5 Track B AVID-DQ](figures/fig_wp5_track_b_avid_dq_supervised_and_control.png)
![Figure 20: WP5 Pareto efficiency](figures/fig_wp5_pareto_efficiency_latency_params.png)

---

## 6. Key Hyperlinked References
- [AVID_Publication_Gate_Report.md](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/blob/aac3c11/research_tests/results/AVID_Publication_Gate_Report.md)
- [s1_to_s8_protocol_summary.json](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/blob/aac3c11/research_tests/results/json/s1_to_s8_protocol_summary.json)
- [RC-12-11 Independent Acceptance Report (PR #29)](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/blob/aac3c11/release/AVID_UNIFIED_RC_2026-12-11/RUNS/sachin/ACCEPTANCE_REPORT.md)
- [WP5_SIX_MODEL_ABLATION_REPORT.md](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/blob/aac3c11/dataset/wp5_six_model_ablation/reports/WP5_SIX_MODEL_ABLATION_REPORT.md)
- [avid_daemon.cpp](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/blob/aac3c11/software/src/inference/avid_daemon.cpp) | [noise_model.cpp](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/blob/aac3c11/software/src/inference/noise_model.cpp) | [d5_oracle_check.py](https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder/blob/aac3c11/scripts/d5_oracle_check.py)
- [Google Sycamore Dataset (`Bauxitiego/surface-code-syndromes`)](https://huggingface.co/datasets/Bauxitiego/surface-code-syndromes)
