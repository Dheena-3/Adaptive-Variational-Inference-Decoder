#!/usr/bin/env python3
"""Generate AVID-DQ Protocol & References, Consolidated Evidence Report, README, and SHA-256 Manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

REFERENCES_MD = """# AVID-DQ: Final Dataset Qualification, Statistical Characterization & Model Selection Test Protocol

## 1. Objective & Governance
The objective of **AVID-DQ** is to produce one consolidated statistical evidence report describing the newly collected AVID syndrome-to-correction dataset, establishing its quality and statistical limitations, and delivering an empirical **model-selection evidence matrix** across three work packages (**WP1 Covariance**, **WP2 Dataset Benchmarking**, **WP3 Variance, Identifiability, DoF & Complexity Constraints**). No predetermined candidate architectures are selected prior to examining the empirical report.

## 2. Work Package Structure & Academic Reference Mapping

### WP1 - Statistical Covariance & Dependency Analysis

| Test / Method | Primary Academic Reference | Application to AVID |
| :--- | :--- | :--- |
| Covariance estimation | Ledoit & Wolf (2004) [R1] | High-dimensional 82-D feature shrinkage & conditioning |
| Correlation and partial correlation | Baba, Shibata & Sibuya (2004) [R5] | Precision-matrix conditional dependence diagnostics |
| Mutual information | Kraskov, Stogbauer & Grassberger (2004) [R2] | Continuous nonlinear dependency estimation (`Obs-82`, time lags) |
| PCA and eigenvalue decomposition | Jolliffe & Cadima (2016) [R3] | Dominant feature covariance directions & spectrum |
| Multicollinearity / VIF | O'Brien (2007) [R4] | Feature & parameter redundancy diagnostics |
| Temporal autocorrelation | Ljung & Box (1978) [R6] | Serial residual autocorrelation (`TMP-04`) |
| Change-point detection | Killick, Fearnhead & Eckley (2012) [R7] | Abrupt noise-regime transitions (`TMP-05`) |
| Stationarity | Kwiatkowski et al. (1992) [R8] | Level/trend-stationarity diagnostics (`TMP-06`) |
| Fisher Information | Rothenberg (1971) [R15] | 21-D noise-parameter local identifiability |

### WP2 - Dataset Benchmarking & Quality Assessment

| Test / Method | Primary Academic Reference | Application to AVID |
| :--- | :--- | :--- |
| KS two-sample test | Smirnov (1948) | Univariate continuous feature distribution comparison |
| Wasserstein distance | Villani (2009) | Earth-mover distributional shift metric (`DB-02`) |
| Jensen-Shannon divergence | Lin (1991) [R11] | Discrete 16-state syndrome divergence (`DB-03`) |
| Maximum Mean Discrepancy | Gretton et al. (2012) [R9] | Multivariate two-sample kernel test over trajectories (`DB-04`) |
| Energy distance | Szekely & Rizzo (2013) [R10] | Multivariate distance statistic (`DB-05`) |
| Shannon & conditional entropy | Shannon (1948) [R12] | Syndrome entropy & irreducible `H(L | S)` ambiguity (`LAB-03/04`) |
| Bootstrap uncertainty | Efron (1979) [R13] | Trajectory-level confidence intervals (`DB-08`) |
| Multiple-testing correction | Holm (1979) [R14] | Family-wise error control across partition comparisons |
| Dataset leakage and validation | Kaufman et al. (2012) [R23] | Physical separation of truth targets from inference inputs (`DQ-07`) |
| Data partitioning | Roberts et al. (2017) [R22] | Dependent-observation separation & LOSO CV |

### WP3 - Variance, Parameter Dependency, DoF & Complexity Constraints

| Test / Method | Primary Academic Reference | Application to AVID |
| :--- | :--- | :--- |
| Variance decomposition / ICC | Shrout & Fleiss (1979) [R19] | Between- vs within-trajectory hierarchical variance (`VAR`) |
| Parameter identifiability | Rothenberg (1971) [R15] | Local FIM nonsingularity & rank analysis (`PAR-03/05`) |
| Profile likelihood | Raue et al. (2009) [R16] | Practical identifiability slices along weak directions (`PAR-07`) |
| Generalized degrees of freedom | Ye (1998) [R17] | Regularized estimator effective flexibility (`DOF-04`) |
| Effective rank | Roy & Vetterli (2007) [R18] | Entropy effective rank vs participation ratio (`DOF-02`) |
| Effective sample size | Kish (1965) [R25]; Geyer (1992) [R26] | Clustering design-effect vs autocorrelation ESS |
| Power analysis | Cohen (1988) [R24] | Minimal detectable effects under trajectory sample size |
| Nested CV | Varma & Simon (2006) [R20] | Regularization selection bias prevention |
| Selection bias & generalization | Cawley & Talbot (2010) [R21] | Overfitting bounds during model complexity selection |

## 3. Methodological Protocol Corrections
1. **Effective Sample Size Distinction:** Kish's design effect (`DEFF = 1 + (m - 1) * ICC`, [R25]) measures intra-trajectory clustering efficiency, whereas Geyer's integrated autocorrelation time ([R26]) measures serial Markov/temporal correlation within sequences. Both are reported separately and never conflated.
2. **Structural vs. Practical Identifiability:** Rothenberg's FIM rank criterion ([R15]) establishes only local structural rank; Raue et al.'s profile likelihood ([R16]) is paired with it to verify finite practical parameter bounds and expose flat gauge orbits.
3. **Separated Cross-Validation Scopes:** Grouped Trajectory CV, Nested CV ([R20], [R21]), and Leave-One-Scenario-Out (LOSO, [R22]) answer fundamentally different generalization questions and are reported separately rather than pooled into a single average score.

## 4. Consolidated Bibliography

### A. Covariance, Correlation and Dimensionality
- **[R1]** Ledoit, O., & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices.* Journal of Multivariate Analysis, 88(2), 365-411. DOI: `https://doi.org/10.1016/S0047-259X(03)00096-4`
- **[R2]** Kraskov, A., Stogbauer, H., & Grassberger, P. (2004). *Estimating mutual information.* Physical Review E, 69, 066138. DOI: `https://doi.org/10.1103/PhysRevE.69.066138`
- **[R3]** Jolliffe, I. T., & Cadima, J. (2016). *Principal component analysis: A review and recent developments.* Philosophical Transactions of the Royal Society A, 374, 20150202. DOI: `https://doi.org/10.1098/rsta.2015.0202`
- **[R4]** O'Brien, R. M. (2007). *A caution regarding rules of thumb for variance inflation factors.* Quality & Quantity, 41, 673-690. DOI: `https://doi.org/10.1007/s11135-006-9018-6`
- **[R5]** Baba, K., Shibata, R., & Sibuya, M. (2004). *Partial correlation and conditional correlation as measures of conditional independence.* Australian & New Zealand Journal of Statistics, 46(4), 657-664. DOI: `https://doi.org/10.1111/j.1467-842X.2004.00360.x`

### B. Temporal Statistics and Distribution Benchmarking
- **[R6]** Ljung, G. M., & Box, G. E. P. (1978). *On a measure of lack of fit in time series models.* Biometrika, 65(2), 297-303. DOI: `https://doi.org/10.1093/biomet/65.2.297`
- **[R7]** Killick, R., Fearnhead, P., & Eckley, I. A. (2012). *Optimal detection of changepoints with a linear computational cost.* Journal of the American Statistical Association, 107(500), 1590-1598. DOI: `https://doi.org/10.1080/01621459.2012.737745`
- **[R8]** Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). *Testing the null hypothesis of stationarity against the alternative of a unit root.* Journal of Econometrics, 54, 159-178. DOI: `https://doi.org/10.1016/0304-4076(92)90104-Y`
- **[R9]** Gretton, A., Borgwardt, K. M., Rasch, M. J., Scholkopf, B., & Smola, A. (2012). *A kernel two-sample test.* Journal of Machine Learning Research, 13, 723-773. URL: `https://jmlr.csail.mit.edu/papers/v13/gretton12a.html`
- **[R10]** Szekely, G. J., & Rizzo, M. L. (2013). *Energy statistics: A class of statistics based on distances.* Journal of Statistical Planning and Inference, 143(8), 1249-1272. DOI: `https://doi.org/10.1016/j.jspi.2013.03.018`
- **[R11]** Lin, J. (1991). *Divergence measures based on the Shannon entropy.* IEEE Transactions on Information Theory, 37(1), 145-151. DOI: `https://doi.org/10.1109/18.61115`

### C. Entropy, Uncertainty and Statistical Estimation
- **[R12]** Shannon, C. E. (1948). *A mathematical theory of communication.* Bell System Technical Journal, 27, 379-423 and 623-656. DOI: `https://doi.org/10.1002/j.1538-7305.1948.tb01338.x`
- **[R13]** Efron, B. (1979). *Bootstrap methods: Another look at the jackknife.* The Annals of Statistics, 7(1), 1-26. DOI: `https://doi.org/10.1214/aos/1176344552`
- **[R14]** Holm, S. (1979). *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics, 6(2), 65-70. URL: `https://www.jstor.org/stable/4615733`

### D. Parameter Identifiability and Degrees of Freedom
- **[R15]** Rothenberg, T. J. (1971). *Identification in parametric models.* Econometrica, 39(3), 577-591. URL: `https://pages.stern.nyu.edu/~dbackus/Identification/id/Rothenberg_id_Econometrica_71.pdf`
- **[R16]** Raue, A., Kreutz, C., Maiwald, T., et al. (2009). *Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood.* Bioinformatics, 25(15), 1923-1929. DOI: `https://doi.org/10.1093/bioinformatics/btp358`
- **[R17]** Ye, J. (1998). *On measuring and correcting the effects of data mining and model selection.* Journal of the American Statistical Association, 93(441), 120-131. DOI: `https://doi.org/10.1080/01621459.1998.10474094`
- **[R18]** Roy, O., & Vetterli, M. (2007). *The effective rank: A measure of effective dimensionality.* European Signal Processing Conference (EUSIPCO). URL: `https://infoscience.epfl.ch/`

### E. Validation, Leakage and Sample Sufficiency
- **[R19]** Shrout, P. E., & Fleiss, J. L. (1979). *Intraclass correlations: Uses in assessing rater reliability.* Psychological Bulletin, 86(2), 420-428. DOI: `https://doi.org/10.1037/0033-2909.86.2.420`
- **[R20]** Varma, S., & Simon, R. (2006). *Bias in error estimation when using cross-validation for model selection.* BMC Bioinformatics, 7, 91. DOI: `https://doi.org/10.1186/1471-2105-7-91`
- **[R21]** Cawley, G. C., & Talbot, N. L. C. (2010). *On over-fitting in model selection and subsequent selection bias in performance evaluation.* Journal of Machine Learning Research, 11, 2079-2107. URL: `https://www.jmlr.org/papers/v11/cawley10a.html`
- **[R22]** Roberts, D. R., et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* Ecography, 40(8), 913-929. DOI: `https://doi.org/10.1111/ecog.02881`
- **[R23]** Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). *Leakage in data mining: Formulation, detection, and avoidance.* ACM Transactions on Knowledge Discovery from Data, 6(4), Article 15. DOI: `https://doi.org/10.1145/2382577.2382579`
- **[R24]** Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum Associates. URL: `https://www.routledge.com/Statistical-Power-Analysis-for-the-Behavioral-Sciences/Cohen/p/book/9780805802832`
- **[R25]** Kish, L. (1965). *Survey Sampling.* John Wiley & Sons. URL: `https://onlinelibrary.wiley.com/doi/book/10.1002/9781118493826`
- **[R26]** Geyer, C. J. (1992). *Practical Markov chain Monte Carlo.* Statistical Science, 7(4), 473-483. DOI: `https://doi.org/10.1214/ss/1177011137`
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_all_reports_and_manifest(
    dataset_root: Path,
    main_manifest: Dict[str, Any],
    wp1: Dict[str, Any],
    wp2: Dict[str, Any],
    wp3: Dict[str, Any],
) -> Dict[str, Any]:
    reports_dir = dataset_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Protocol & Academic References
    proto_path = reports_dir / "AVID_DQ_Protocol_and_References.md"
    proto_path.write_text(REFERENCES_MD.strip() + "\n", encoding="utf-8")

    # 2. Consolidated Statistical Evidence Report
    sp = wp1["structural_profile"]
    bcov = wp1["binary_syndrome_cov"]
    ocov = wp1["epoch_obs82_cov"]
    dq = wp2["integrity_dq01_to_dq10"]
    sc_b = wp2["scenario_benchmark"]
    var_d = wp3["variance_decomposition"]
    pid = wp3["parameter_identifiability"]
    dof = wp3["dof_and_sample_sufficiency"]

    lines: List[str] = [
        "# AVID-DQ Consolidated Statistical Evidence Report",
        "",
        f"- **Dataset Version:** `{main_manifest.get('dataset_version')}`",
        f"- **Source Git SHA (`C_code`):** `{main_manifest.get('git_commit')}`",
        f"- **Independent Trajectories:** `{sp['independent_trajectories']}` (`4096` QEC rounds/trajectory = `{sp['total_records_shots']}` continuous shot records, `{sp['total_records_epochs']}` epoch windows)",
        "",
        "---",
        "",
        "## 1. WP1 — Dataset Structural Profile & Statistical Covariance",
        "",
        "| Quantity | Measured Value |",
        "| :--- | ---: |",
        f"| Total shot records | `{sp['total_records_shots']}` |",
        f"| Independent trajectories | `{sp['independent_trajectories']}` (`24` train / `8` val / `16` test) |",
        f"| Syndrome rounds per trajectory | `{sp['syndrome_rounds_per_trajectory']}` |",
        f"| Input dimensions | Shot `8` binary checks (`s_x[0..3], s_z[0..3]`); Epoch `82-D` non-leaky obs |",
        f"| Target dimensions | Logical `Z` binary (`2` classes), Joint `X/Z` (`4`), 9-qubit correction mask |",
        f"| Noise scenarios | `{sp['number_of_noise_scenarios']}` (`stationary`, `correlated`, `burst`, `drifting`) |",
        f"| Valid both-basis observations | `{sp['valid_observations']}` (dropouts X=`{sp['invalid_observations_x']}`, Z=`{sp['invalid_observations_z']}`) |",
        f"| Ambiguous syndrome records (Z) | `{sp['ambiguous_syndrome_records']}` |",
        f"| Calibration-labelled records | `{sp['calibration_labelled_records']}` |",
        "",
        "### Covariance & Conditioning (`COV-01`..`COV-10`, `1.3 X/Z`, `1.4 TMP-01`..`07`, `1.5 Parameter Cov`)",
        f"- **Binary Syndrome Matrix (`8-D`):** max off-diagonal `|phi| = {bcov['cov01_pearson_or_phi_max_abs_offdiag']:.4f}`, max discrete MI `= {bcov['cov04_mi_max_offdiag_nats']:.5f}` nats, sample `cond = {bcov['cov08_condition_number_sample']:.2f}`, max VIF `= {bcov['cov09_vif_max']:.4f}`.",
        f"- **Epoch Feature Matrix (`82-D`):** sample `cond = {ocov['cov08_condition_number_sample']:.2e}`, Ledoit-Wolf shrinkage `rho = {ocov['cov10_ledoit_wolf_shrinkage']:.4f}` reduces `cond` to `{ocov['cov08_condition_number_lw']:.2f}` ([R1]).",
        "- **Temporal Dynamics (`TMP-01`..`TMP-07`):**",
        "  - `stationary`: per-traj lag-1 ACF `= " + f"{wp1['temporal_by_scenario']['stationary']['per_trajectory_lag1_acf_mean']:.3f}`, KPSS stationary@5% `= {wp1['temporal_by_scenario']['stationary']['tmp06_kpss_stationary_at_05']}`",
        "  - `correlated`: per-traj lag-1 ACF `= " + f"{wp1['temporal_by_scenario']['correlated']['per_trajectory_lag1_acf_mean']:.3f}`, KPSS stationary@5% `= {wp1['temporal_by_scenario']['correlated']['tmp06_kpss_stationary_at_05']}`",
        "  - `burst`: per-traj lag-1 ACF `= " + f"{wp1['temporal_by_scenario']['burst']['per_trajectory_lag1_acf_mean']:.3f}`, detected 2-CP burst window epochs `[{wp1['temporal_by_scenario']['burst']['tmp05_best_2cp']['t1']}, {wp1['temporal_by_scenario']['burst']['tmp05_best_2cp']['t2']}]`",
        "  - `drifting`: per-traj lag-1 ACF `= " + f"{wp1['temporal_by_scenario']['drifting']['per_trajectory_lag1_acf_mean']:.3f}`, Ljung-Box p<0.05 fraction `= {wp1['temporal_by_scenario']['drifting']['per_trajectory_ljung_box_p_lt_05_frac']:.2f}`",
        f"- **Plots:** [fig_wp1_feature_corr_and_mi.png](../wp1_covariance/plots/fig_wp1_feature_corr_and_mi.png), [fig_wp1_xz_and_temporal_dynamics.png](../wp1_covariance/plots/fig_wp1_xz_and_temporal_dynamics.png), [fig_wp1_param_cov_and_fim.png](../wp1_covariance/plots/fig_wp1_param_cov_and_fim.png)",
        "",
        "---",
        "",
        "## 2. WP2 — Dataset Integrity, 4-Scenario Distributions & Logical Ambiguity",
        "",
        "### Integrity Gates (`DQ-01`..`DQ-10`)",
        f"- Unique `record_id` (`DQ-03`): `{dq['DQ-03_unique_record_ids']}` | X/Z syndrome ordering (`DQ-04`): `{dq['DQ-04_syndrome_ordering_100pct']}` | 100% stabilizer-equivalent reference corrections (`DQ-06`): `{dq['DQ-06_correction_equivalence_100pct']}`",
        f"- Zero ground-truth leakage in ordinary inference files (`DQ-07`): `{dq['DQ-07_zero_ground_truth_leakage']}` | Byte-exact seed determinism (`DQ-08`): `{dq['DQ-08_seed_reproducibility']}` | Trajectory/seed partition disjointness (`DQ-10`): `{dq['DQ-10_partition_trajectory_disjoint']}`",
        "",
        "### Scenario-Wise Benchmarks & Logical Ambiguity (`LAB-01`..`LAB-08`)",
        "",
        "| Scenario | Traj | Shots | `H(S)` (bits) | `H(L)` (bits) | Cond. `H(L\\|S)` | Static LER | Bayes Floor | Ambig Frac |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc in ("stationary", "correlated", "burst", "drifting"):
        r = sc_b[sc]
        lines.append(
            f"| `{sc}` | {r['trajectories']} | {r['shots']} | {r['syndrome_entropy_bits']:.4f} | {r['lab03_logical_entropy_bits']:.4f} | "
            f"{r['lab04_conditional_entropy_emp_bits']:.4f} | {100*r['empirical_static_ler_mean']:.3f}% | {100*r['lab08_bayes_floor_ler']:.3f}% | {100*r['lab07_ambiguous_syndrome_fraction']:.2f}% |"
        )
    lines += [
        "",
        "- **Plots:** [fig_wp2_ambiguity_and_bayes_floor.png](../wp2_benchmarking/plots/fig_wp2_ambiguity_and_bayes_floor.png), [fig_wp2_distribution_similarity.png](../wp2_benchmarking/plots/fig_wp2_distribution_similarity.png)",
        "- **Partition Similarity CSV (`DB-01`..`DB-08`):** [wp2_distributional_similarity.csv](../wp2_benchmarking/results/wp2_distributional_similarity.csv)",
        "",
        "---",
        "",
        "## 3. WP3 — Variance Decomposition, Identifiability, DoF & Model-Selection Evidence Matrix",
        "",
        f"- **Hierarchical Variance (`VAR` + ICC [R19]):** Epoch-level `ICC(1) = {var_d['var02_03_epoch_ler_hierarchical']['icc']:.4f}`, shot-level binary `ICC(1) = {var_d['var02_03_binary_logical_hierarchical']['icc']:.5f}`.",
        f"- **Separated ESS Definitions:** Kish clustering ESS on epochs `= {dof['ess_kish_design_effect']['epoch_level']['kish_ess']:.1f} / 768` (`DEFF={dof['ess_kish_design_effect']['epoch_level']['deff']:.2f}`, [R25]) vs. Geyer autocorrelation ESS on epoch series `= {dof['ess_geyer_autocorrelation']['epoch_ler']['geyer_ess']:.1f} / 768` ([R26]).",
        f"- **Structural vs Practical Identifiability ([R15], [R16]):** `16-state` Jacobian rank `= {pid['par03_jacobian_rank_16state']}/21`, `32-state` calibrated rank `= {pid['par03_jacobian_rank_32state_calibrated']}/21`, unregularized FIM `cond = {pid['par05_06_fim_condition_number_unregularized']:.2e}` -> regularized MAP `cond = {pid['par06_fim_condition_number_map_prior05']:.2f}`.",
        f"- **Effective DoF ([R17], [R18]):** Obs-82 algebraic rank `= {dof['dof01_algebraic_rank_obs82']}/82`, Roy-Vetterli entropy rank `r_eff = {dof['dof02_entropy_effective_rank_obs82']:.2f}`, participation ratio `r_PR = {dof['dof02_participation_ratio_obs82']:.2f}`, ridge GDF (`lambda=10`) `= {dof['dof04_ridge_effective_dof']['lambda_10.0']:.2f}`.",
        f"- **Separated CV Protocols ([R20], [R21], [R22]):** Grouped 4-fold best RMSE `= {min(dof['cv_strategies_separated']['grouped_4fold_trajectory_cv_rmse_by_lambda'].values()):.5f}`, Nested CV RMSE `= {dof['cv_strategies_separated']['nested_cv_outer_rmse_mean']:.5f}`, LOSO RMSE: stationary `{dof['cv_strategies_separated']['leave_one_scenario_out_rmse']['stationary']:.5f}`, correlated `{dof['cv_strategies_separated']['leave_one_scenario_out_rmse']['correlated']:.5f}`, burst `{dof['cv_strategies_separated']['leave_one_scenario_out_rmse']['burst']:.5f}`, drifting `{dof['cv_strategies_separated']['leave_one_scenario_out_rmse']['drifting']:.5f}`.",
        f"- **Cohen Power (`alpha=0.05` [R24]):** `MDE(N=48, power=0.90) = {dof['cohen_power_summary']['mde_overall_n48_power90']:.5f}`; `MDE(N=12/scenario, power=0.80) = {dof['cohen_power_summary']['mde_per_scenario_n12_power80']:.5f}`.",
        "",
        "### Model-Selection Evidence Matrix (No Predetermined Models)",
        "",
        "| Constraint Dimension | Measured Empirical Evidence | Statistical Model-Complexity Implication |",
        "| :--- | :--- | :--- |",
    ]
    for row in wp3["model_selection_evidence_matrix"]:
        lines.append(f"| **{row['constraint_dimension']}** | {row['measured_evidence']} | {row['statistical_implication']} |")
    lines += [
        "",
        "- **Plots:** [fig_wp3_variance_and_cv_strategies.png](../wp3_complexity/plots/fig_wp3_variance_and_cv_strategies.png), [fig_wp3_profile_likelihood_and_dof.png](../wp3_complexity/plots/fig_wp3_profile_likelihood_and_dof.png)",
    ]
    evidence_path = reports_dir / "AVID_DQ_Statistical_Evidence_Report.md"
    evidence_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Root dataset/README.md
    readme_lines = [
        "# AVID Dataset & AVID-DQ Statistical Qualification Archive",
        "",
        f"- **Dataset Version:** `{main_manifest.get('dataset_version')}`",
        f"- **Source Git Commit:** `{main_manifest.get('git_commit')}`",
        f"- **Primary Reproduction Command:** `python3 scripts/run_avid_dq_pipeline.py --require-clean` (or `bash run_scripts/run_avid_dq.sh`)",
        "",
        "## Directory Layout",
        "- `main/` — Longer-duration `48`-trajectory (`4,096` rounds each = `196,608` shots) syndrome-to-correction dataset with physically separated ordinary inference inputs (`avid_dq_inputs_shots.csv`, `avid_dq_epochs_inputs.jsonl`) and simulator truth targets (`avid_dq_truth_targets.csv`, `avid_dq_true_theta_epochs.jsonl`), `dataset_sha256.json`, and `main/tests/`.",
        "- `wp1_covariance/` — WP1 structural profile, `COV-01..10`, X/Z dependency, `TMP-01..07`, 21-D parameter covariance, `results/`, `plots/`, `logs/`, and `tests/`.",
        "- `wp2_benchmarking/` — WP2 integrity `DQ-01..10`, 4-scenario benchmarks, `DB-01..08`, `LAB-01..08`, rare-event CIs, `results/`, `plots/`, `logs/`, and `tests/`.",
        "- `wp3_complexity/` — WP3 hierarchical variance/ICC, structural & Raue profile-likelihood identifiability, DoF, Kish vs Geyer ESS, separated CV strategies, power, and neutral evidence matrix, `results/`, `plots/`, `logs/`, and `tests/`.",
        "- `reports/` — [AVID_DQ_Protocol_and_References.md](reports/AVID_DQ_Protocol_and_References.md) (with academic references R1-R26) and [AVID_DQ_Statistical_Evidence_Report.md](reports/AVID_DQ_Statistical_Evidence_Report.md).",
    ]
    (dataset_root / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    # 4. Root dataset/DATASET_MANIFEST.json indexing every artifact cleanly
    artifacts: Dict[str, Dict[str, Any]] = {}
    for p in sorted(dataset_root.rglob("*")):
        if not p.is_file() or p.name == "DATASET_MANIFEST.json":
            continue
        if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        rel = str(p.relative_to(dataset_root)).replace("\\", "/")
        artifacts[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    root_manifest = {
        "dataset_version": main_manifest.get("dataset_version"),
        "git_commit": main_manifest.get("git_commit"),
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    (dataset_root / "DATASET_MANIFEST.json").write_text(json.dumps(root_manifest, indent=2) + "\n", encoding="utf-8")
    return root_manifest
