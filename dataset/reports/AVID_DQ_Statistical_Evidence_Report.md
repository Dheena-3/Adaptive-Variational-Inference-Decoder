# AVID-DQ Consolidated Statistical Evidence Report

- **Dataset Version:** `avid-dq-v1.0.0`
- **Source Git SHA (`C_code`):** `bfa494e86fde44a81d21183f6fa10f4be3c8f809`
- **Independent Trajectories:** `48` (`4096` QEC rounds/trajectory = `196608` continuous shot records, `768` epoch windows)

---

## 1. WP1 — Dataset Structural Profile & Statistical Covariance

| Quantity | Measured Value |
| :--- | ---: |
| Total shot records | `196608` |
| Independent trajectories | `48` (`24` train / `8` val / `16` test) |
| Syndrome rounds per trajectory | `[4096]` |
| Input dimensions | Shot `8` binary checks (`s_x[0..3], s_z[0..3]`); Epoch `82-D` non-leaky obs |
| Target dimensions | Logical `Z` binary (`2` classes), Joint `X/Z` (`4`), 9-qubit correction mask |
| Noise scenarios | `4` (`stationary`, `correlated`, `burst`, `drifting`) |
| Valid both-basis observations | `193492` (dropouts X=`1585`, Z=`1543`) |
| Ambiguous syndrome records (Z) | `19502` |
| Calibration-labelled records | `24204` |

### Covariance & Conditioning (`COV-01`..`COV-10`, `1.3 X/Z`, `1.4 TMP-01`..`07`, `1.5 Parameter Cov`)
- **Binary Syndrome Matrix (`8-D`):** max off-diagonal `|phi| = 0.2184`, max discrete MI `= 0.01612` nats, sample `cond = 7.77`, max VIF `= 1.0914`.
- **Epoch Feature Matrix (`82-D`):** sample `cond = 1.11e+15`, Ledoit-Wolf shrinkage `rho = 0.0076` reduces `cond` to `4840.22` ([R1]).
- **Temporal Dynamics (`TMP-01`..`TMP-07`):**
  - `stationary`: per-traj lag-1 ACF `= 0.084`, KPSS stationary@5% `= False`
  - `correlated`: per-traj lag-1 ACF `= -0.116`, KPSS stationary@5% `= True`
  - `burst`: per-traj lag-1 ACF `= 0.590`, detected 2-CP burst window epochs `[6, 11]`
  - `drifting`: per-traj lag-1 ACF `= 0.468`, Ljung-Box p<0.05 fraction `= 0.75`
- **Plots:** [fig_wp1_feature_corr_and_mi.png](../wp1_covariance/plots/fig_wp1_feature_corr_and_mi.png), [fig_wp1_xz_and_temporal_dynamics.png](../wp1_covariance/plots/fig_wp1_xz_and_temporal_dynamics.png), [fig_wp1_param_cov_and_fim.png](../wp1_covariance/plots/fig_wp1_param_cov_and_fim.png)

---

## 2. WP2 — Dataset Integrity, 4-Scenario Distributions & Logical Ambiguity

### Integrity Gates (`DQ-01`..`DQ-10`)
- Unique `record_id` (`DQ-03`): `True` | X/Z syndrome ordering (`DQ-04`): `True` | 100% stabilizer-equivalent reference corrections (`DQ-06`): `True`
- Zero ground-truth leakage in ordinary inference files (`DQ-07`): `True` | Byte-exact seed determinism (`DQ-08`): `True` | Trajectory/seed partition disjointness (`DQ-10`): `True`

### Scenario-Wise Benchmarks & Logical Ambiguity (`LAB-01`..`LAB-08`)

| Scenario | Traj | Shots | `H(S)` (bits) | `H(L)` (bits) | Cond. `H(L\|S)` | Static LER | Bayes Floor | Ambig Frac |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stationary` | 12 | 49152 | 1.0495 | 0.2660 | 0.0903 | 3.217% | 2.529% | 9.49% |
| `correlated` | 12 | 49152 | 1.8024 | 0.3386 | 0.1502 | 6.525% | 4.331% | 9.21% |
| `burst` | 12 | 49152 | 1.2504 | 0.2773 | 0.0979 | 3.508% | 2.812% | 10.08% |
| `drifting` | 12 | 49152 | 1.4046 | 0.3097 | 0.1004 | 4.289% | 3.573% | 10.89% |

- **Plots:** [fig_wp2_ambiguity_and_bayes_floor.png](../wp2_benchmarking/plots/fig_wp2_ambiguity_and_bayes_floor.png), [fig_wp2_distribution_similarity.png](../wp2_benchmarking/plots/fig_wp2_distribution_similarity.png)
- **Partition Similarity CSV (`DB-01`..`DB-08`):** [wp2_distributional_similarity.csv](../wp2_benchmarking/results/wp2_distributional_similarity.csv)

---

## 3. WP3 — Variance Decomposition, Identifiability, DoF & Model-Selection Evidence Matrix

- **Hierarchical Variance (`VAR` + ICC [R19]):** Epoch-level `ICC(1) = 0.7011`, shot-level binary `ICC(1) = 0.00630`.
- **Separated ESS Definitions:** Kish clustering ESS on epochs `= 66.7 / 768` (`DEFF=11.52`, [R25]) vs. Geyer autocorrelation ESS on epoch series `= 642.7 / 768` ([R26]).
- **Structural vs Practical Identifiability ([R15], [R16]):** `16-state` Jacobian rank `= 9/21`, `32-state` calibrated rank `= 13/21`, unregularized FIM `cond = 1.72e+17` -> regularized MAP `cond = 3439.39`.
- **Effective DoF ([R17], [R18]):** Obs-82 algebraic rank `= 67/82`, Roy-Vetterli entropy rank `r_eff = 19.51`, participation ratio `r_PR = 11.59`, ridge GDF (`lambda=10`) `= 41.83`.
- **Separated CV Protocols ([R20], [R21], [R22]):** Grouped 4-fold best RMSE `= 0.01053`, Nested CV RMSE `= 0.01077`, LOSO RMSE: stationary `0.00849`, correlated `0.02790`, burst `0.01004`, drifting `0.01311`.
- **Cohen Power (`alpha=0.05` [R24]):** `MDE(N=48, power=0.90) = 0.01618`; `MDE(N=12/scenario, power=0.80) = 0.01117`.

### Model-Selection Evidence Matrix (No Predetermined Models)

| Constraint Dimension | Measured Empirical Evidence | Statistical Model-Complexity Implication |
| :--- | :--- | :--- |
| **Feature Multicollinearity & Shrinkage** | Obs-82 algebraic rank=67/82, entropy r_eff=19.51, PR=11.59; sample cond=1.11e+15 vs LW cond=4840.22. | Raw unregularized linear/quadratic expansions over 82-D features are severely ill-conditioned; supportable candidate classes require shrinkage/L2 regularization, bottleneck compression (~16-24 effective dims), or tree/margin splits invariant to monotonic scaling. |
| **Effective Sample Size & Capacity Budget** | 48 independent trajectories (24 train / 8 val / 16 test); epoch Kish ESS=66.7/768 (ICC=0.701), nested CV min RMSE achieved at strong L2 penalty (chosen lambdas=[100.0, 100.0, 10.0, 10.0]). | High-capacity unregularized models risk trajectory memorization; candidate architectures evaluated on held-out trajectories/scenarios should constrain effective DoF well below ~150-300 effective observations unless trained across generated multi-seed trajectories. |
| **Cross-Basis Dependency & Syndrome Ambiguity** | Within-Z/X pairwise phi rises under correlated noise; H(L|S) in correlated scenario=0.150 bits with ambiguous fraction=0.092. | Single-shot static mappings hit an irreducible conditional-entropy wall at tied syndromes; candidate predictors need mechanisms to ingest sliding-window context, posterior/calibration statistics, or nonlinear pair-interaction terms. |
| **Non-Stationarity, Abrupt Bursts & Drift Timescales** | Burst lag-1 ACF=0.590, Drifting lag-1 ACF=0.468, Drifting KPSS stationary_at_05=True. | Stationary i.i.d. assumptions fail under burst and drift scenarios; the candidate suite should contrast memoryless/windowed tabular baselines against sequence/temporal-state models validated via LOSO CV. |
| **Structural vs Practical Parameter Identifiability** | 16-state structural rank=9/21 vs 32-state=13/21; unregularized FIM cond=1.72e+17; Raue profile likelihood confirms residual gauge orbits. | Any candidate that directly consumes or predicts physical 21-D parameters must use posterior regularization/uncertainty weights rather than treating unregularized MLE parameter coordinates as orthogonal inputs. |

- **Plots:** [fig_wp3_variance_and_cv_strategies.png](../wp3_complexity/plots/fig_wp3_variance_and_cv_strategies.png), [fig_wp3_profile_likelihood_and_dof.png](../wp3_complexity/plots/fig_wp3_profile_likelihood_and_dof.png)
