# AVID-DQ Final Consolidated Statistical Qualification Report

- **Dataset Version:** `avid-dq-v1.0.0` (`layer1_canonical_stimulus_only`)
- **Source Git Commit:** `861a84881c3115a3256c075b4849d86b733557cf`
- **Sample Dimensions:** `96` trajectories (`{'train': 196608, 'val': 65536, 'test': 131072}`) = `393216` shots (`1536` epochs)

---

## 1. WP1 — Structural Profile & Statistical Covariance
- **Binary Syndrome (`8-D`):** max off-diagonal `|phi| = 0.2143`, max discrete MI `= 0.01498` nats, sample `cond = 7.41`, max VIF `= 1.0875`.
- **Epoch Feature Matrix (`82-D`):** sample `cond = 1.15e+15`, Ledoit-Wolf shrinkage `rho = 0.0039` -> `cond = 9482.60` ([R1]).
- **Causal Caveat:** Cross-basis `X/Z` phi/MI reflects shared temporal/readout gating and does not prove physical `X/Z` qubit crosstalk.
- **WP1 Report:** [WP1_REPORT.md](../wp1_covariance/WP1_REPORT.md)

---

## 2. WP2 — Dataset Integrity, Distributional Similarity & Logical Ambiguity
- **Integrity (`DQ-01..10`):** Zero leakage=`True`, 100% syndrome order=`True`, 100% stabilizer equivalence=`True`, seed reproducibility=`True`, zero overlaps=`True`.

| Scenario | Traj | Shots | `H(S)` | `H(L)` | `H(L\|S)` | Static LER | Bayes Floor | Ambig Frac |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stationary` | 24 | 98304 | 1.0440 | 0.2688 | 0.0900 | 3.152% | 2.529% | 9.47% |
| `correlated` | 24 | 98304 | 1.8153 | 0.4181 | 0.1870 | 7.489% | 4.028% | 8.16% |
| `burst` | 24 | 98304 | 1.2516 | 0.3234 | 0.1205 | 4.189% | 2.792% | 9.33% |
| `drifting` | 24 | 98304 | 1.3965 | 0.3565 | 0.1390 | 4.818% | 3.193% | 9.85% |

- **WP2 Report:** [WP2_REPORT.md](../wp2_benchmarking/WP2_REPORT.md)

---

## 3. WP3 — Variance Decomposition, Identifiability, DoF & Complexity Constraints
- **Hierarchical ICC ([R19]):** Epoch `ICC(1) = 0.6469`, Shot `ICC(1) = 0.01254`.
- **Separated ESS ([R25], [R26]):** Epoch Kish clustering ESS `= 143.5` vs Geyer autocorrelation ESS `= 1234.9`.
- **Identifiability ([R15], [R16]):** `16-state` rank `= 9/21`, `32-state` rank `= 13/21`, unregularized FIM `cond = 7.37e+16` -> regularized `cond = 1474.09`.
- **Separated CV ([R20], [R21], [R22]):** Grouped RMSE `= 0.01392`, Nested RMSE `= 0.01415`, LOSO max RMSE `= 0.02664`.
- **WP3 Report & Evidence Matrix:** [WP3_REPORT.md](../wp3_complexity/WP3_REPORT.md) | [AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md](AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md)

---

## 4. WP4 — Google Sycamore External Validation (`Bauxitiego/surface-code-syndromes`)
- **Scope & Scale:** `130` Sycamore experiments (`1,300,000` held-out test shots + `325,000` sampled train shots) compared against `393,216` AVID-DQ shots (`WP4 C_code`: `69b33c4c02355f6ce78695623d58abddfd7df212`).

### 4.1 T1 & T2 — Detection-Event Distributions and Spatial Correlations (`d=3`)
| Basis | AVID Scenario | Google Bulk `p_det` | AVID `p_det` | 16-State `KL` (bits) | 16-State `JSD` (bits) | `W1` | `|Phi|` Cosine | CompatVec-12 `MMD^2` (`p`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `X` | `stationary` | 0.1436 | 0.0451 | 0.17392 | 0.03064 | 0.10938 | 0.5555 | 1.6444 (0.005) |
| `X` | `correlated` | 0.1436 | 0.0461 | 0.16063 | 0.02983 | 0.10522 | 0.5491 | 1.5380 (0.005) |
| `X` | `burst` | 0.1436 | 0.0464 | 0.16783 | 0.03070 | 0.10425 | 0.5692 | 1.6955 (0.005) |
| `X` | `drifting` | 0.1436 | 0.0463 | 0.16489 | 0.03025 | 0.10448 | 0.5644 | 1.6458 (0.005) |
| `Z` | `stationary` | 0.1444 | 0.0938 | 0.11930 | 0.03111 | 0.07746 | 0.5522 | 1.6693 (0.005) |
| `Z` | `correlated` | 0.1444 | 0.1802 | 0.25844 | 0.07475 | 0.42278 | 0.5486 | 1.5413 (0.005) |
| `Z` | `burst` | 0.1444 | 0.1156 | 0.13459 | 0.03804 | 0.16458 | 0.5657 | 1.7115 (0.005) |
| `Z` | `drifting` | 0.1444 | 0.1331 | 0.16772 | 0.04835 | 0.23443 | 0.5604 | 1.6457 (0.005) |

- **T3 Temporal Dynamics (`r=25`):** Google `d=3/d=5` bulk rates `= 0.1446-0.1630`, within-sequence lag-1 ACF `= 0.1091-0.1239`, linear drift slopes `= 0.00487-0.00731`; AVID 25-round blocks show lag-1 ACF `= 0.3424-0.3923`.

### 4.2 T4 — Logical Decoding Performance (`1,300,000` Test Shots) & `d=3, r=1` Boundary Floor
| Config | `static_majority_prior` LER | `avid_eb_llr_compatible` LER | `google_pymatching` LER | `google_correlated_matching` LER |
| :--- | ---: | ---: | ---: | ---: |
| `d=3, X` | 39.609% | 39.829% | 28.732% | 27.056% |
| `d=3, Z` | 39.871% | 40.247% | 28.470% | 26.450% |
| `d=5, X` | 44.252% | 44.685% | 29.358% | 26.656% |
| `d=5, Z` | 43.549% | 43.910% | 28.337% | 25.620% |

- **`d=3, r=1` 16-State Boundary Bayes Floor:** `bX` `H(L|S) = 0.314702` bits (`Bayes = 8.320%` vs `PyMatching = 1.710%`); `bZ` `H(L|S) = 0.294458` bits (`Bayes = 7.775%` vs `PyMatching = 1.808%`). Paired McNemar `google_pymatching` vs `avid_eb_llr_compatible` is `p < 1e-300` across all 4 `(d, basis)` strata.

### 4.3 T5 — Cross-Condition Generalization
| Transfer Task | Transfer LER (95% CI) | Transfer Gap (`pp`) | Transfer ECE |
| :--- | ---: | ---: | ---: |
| `google_d3_to_google_d5` | 52.882% (52.690%-53.073%) | +8.585 | 0.3567 |
| `google_bZ_to_google_bX` | 41.657% (41.537%-41.777%) | +0.127 | 0.0404 |
| `google_bX_to_google_bZ` | 41.721% (41.601%-41.841%) | -0.019 | 0.0404 |
| `google_d3_centers_35_53_to_57_75` | 40.619% (40.486%-40.753%) | -0.237 | 0.0528 |
| `google_short_r1to11_to_long_r13to25` | 48.343% (48.226%-48.460%) | -0.001 | 0.0993 |
| `avid_dq_train_to_google_d3_test` | 39.755% (39.661%-39.849%) | -0.553 | 0.0608 |
| `avid_dq_train_to_google_d5_test` | 45.425% (45.233%-45.616%) | +1.129 | 0.0766 |
| `google_d3_train_to_avid_dq_test` | 48.417% (45.704%-51.140%) | +1.390 | 0.4726 |

### 4.4 WP4 Methodological Limitations
- Detector correlations do not establish physical XX, XZ, or ZZ qubit crosstalk.
- Google Sycamore shots do not contain controlled labels matching AVID-DQ synthetic burst or drift regimes.
- Google experimental shots are grouped by experiment/calibration run rather than 96 independent trajectories.
- d=5 and multi-round space-time Google streams cannot be fed raw into single-round d=3 code-capacity Obs-82 without compatible projection.

- **WP4 Report & Feature Mapping:** [WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md](../wp4_google_external_validation/reports/WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md) | [WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md](../wp4_google_external_validation/reports/WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md)
- **WP4 Figures:** [T1](../wp4_google_external_validation/plots/fig_wp4_t1_distributions.png) | [T2](../wp4_google_external_validation/plots/fig_wp4_t2_spatial_correlations.png) | [T3](../wp4_google_external_validation/plots/fig_wp4_t3_temporal_dynamics.png) | [T4](../wp4_google_external_validation/plots/fig_wp4_t4_decoding_benchmark.png) | [T5](../wp4_google_external_validation/plots/fig_wp4_t5_cross_condition_transfer.png)
