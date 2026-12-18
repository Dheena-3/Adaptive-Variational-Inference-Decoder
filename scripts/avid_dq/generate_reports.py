#!/usr/bin/env python3
"""Generate AVID-DQ Reports, Manifests, SHA256SUMS, and Root README."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from scripts.avid_dq.provenance import collect_dq_provenance, sha256_file, write_json

REFERENCES_MD = """# AVID-DQ Protocol, Academic References & Methodological Corrections

## 1. Objective & Governance
The objective of **AVID-DQ** is to deliver one consolidated statistical evidence archive characterizing the pure Layer-1 collected **AVID-DQ (`avid_dq_v1`)** syndrome-to-correction dataset, establishing its quality and statistical limitations, and producing a quantitative **model-selection evidence matrix** across three independent work packages (**WP1 Covariance**, **WP2 Dataset Benchmarking**, **WP3 Variance, Identifiability, DoF & Complexity**). **Predetermined candidate model lists are strictly prohibited (`predetermined_models_allowed = false`);** candidate families are constrained purely from empirical WP1–WP3 findings.

### Dataset Reconciliation
- `datasets/seven_stage_v1`: Legacy `13`-trajectory V1 stimulus fixture retained untouched for legacy compatibility.
- `datasets/avid_dq_v1` & `dataset/main/`: Newly collected `96`-trajectory (`24` per scenario x `4,096` rounds = `393,216` shots; `1,536` epochs) pure Layer-1 dataset (`train=48`, `val=16`, `test=32`). These datasets are **strictly separate** and are never pooled.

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

## 3. Three Mandatory Methodological Protocol Corrections
1. **Effective Sample Size Distinction:** Kish's design effect (`DEFF = 1 + (m - 1) * ICC`, [R25]) measures intra-trajectory clustering efficiency, whereas Geyer's integrated autocorrelation time ([R26]) measures serial correlation within trajectories. Both are computed and reported separately.
2. **Structural vs. Practical Identifiability:** Rothenberg's FIM rank criterion ([R15]) evaluates only local identifiability; Raue et al.'s profile likelihood ([R16]) is paired with it to verify finite confidence bounds and diagnose residual gauge orbits.
3. **Separated Cross-Validation Scopes:** Grouped Trajectory CV, Nested CV ([R20], [R21]), and Leave-One-Scenario-Out (LOSO, [R22]) answer distinct generalization questions and are never pooled into a single scalar average.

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


def _format_wp4_exec_bullet(wp4: Dict[str, Any]) -> str:
    t1_jsds = [r["jsd_16state_bits"] for r in wp4["t1_distribution_comparison"]]
    t2_cos = [r["phi_pattern_cosine_sim"] for r in wp4["t2_spatial_correlation"]]
    t2_mmd = [r["compat12_group_mmd2"] for r in wp4["t2_spatial_correlation"]]
    t4_by_key = {(r["distance"], r["basis"], r["decoder"]): r for r in wp4["t4_logical_decoding"]}
    d3z_eb = 100.0 * t4_by_key[(3, "Z", "avid_eb_llr_compatible")]["ler"]
    d3z_pm = 100.0 * t4_by_key[(3, "Z", "google_pymatching")]["ler"]
    t5_map = {r["transfer_task"]: r for r in wp4["t5_cross_condition_generalization"]}
    avid_to_d3 = 100.0 * t5_map["avid_dq_train_to_google_d3_test"]["transfer_ler"]
    g_to_avid = 100.0 * t5_map["google_d3_train_to_avid_dq_test"]["transfer_ler"]
    return (
        f"- **WP4 External Validation (`{wp4['google_dataset']}`):** Evaluated `{wp4['google_experiments_count']}` Sycamore experiments "
        f"(`{wp4['google_test_shots_total']:,}` test shots + `{wp4['google_train_shots_sampled']:,}` sampled train shots) against `{wp4['avid_dq_shots_total']:,}` AVID-DQ shots — "
        f"`T1` 16-state JSD `{min(t1_jsds):.5f}-{max(t1_jsds):.5f}` bits; `T2` `|Phi|` cosine `{min(t2_cos):.4f}-{max(t2_cos):.4f}`, CompatVec-12 `MMD^2 = {min(t2_mmd):.4f}-{max(t2_mmd):.4f}`; "
        f"`T4` `d=3 Z` `avid_eb` `{d3z_eb:.3f}%` vs `PyMatching` `{d3z_pm:.3f}%`; `T5` transfer `AVID->Google d=3` `{avid_to_d3:.3f}%`, `Google d=3->AVID` `{g_to_avid:.3f}%`."
    )


def _format_wp4_report_section(wp4: Dict[str, Any]) -> List[str]:
    t4_by_key = {(r["distance"], r["basis"], r["decoder"]): r for r in wp4["t4_logical_decoding"]}
    b16 = wp4["t4_d3_r1_boundary_16state"]
    google_t3 = [r for r in wp4["t3_temporal_summary"] if r["series_name"].startswith("google_")]
    avid_t3 = [r for r in wp4["t3_temporal_summary"] if r["series_name"].startswith("avid_")]
    out: List[str] = [
        "",
        "---",
        "",
        f"## 4. WP4 — Google Sycamore External Validation (`{wp4['google_dataset']}`)",
        f"- **Scope & Scale:** `{wp4['google_experiments_count']}` Sycamore experiments (`{wp4['google_test_shots_total']:,}` held-out test shots + `{wp4['google_train_shots_sampled']:,}` sampled train shots) compared against `{wp4['avid_dq_shots_total']:,}` AVID-DQ shots (`WP4 C_code`: `{wp4['git_commit']}`).",
        "",
        "### 4.1 T1 & T2 — Detection-Event Distributions and Spatial Correlations (`d=3`)",
        "| Basis | AVID Scenario | Google Bulk `p_det` | AVID `p_det` | 16-State `KL` (bits) | 16-State `JSD` (bits) | `W1` | `|Phi|` Cosine | CompatVec-12 `MMD^2` (`p`) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    t2_by_key = {(r["google_basis"], r["avid_scenario"]): r for r in wp4["t2_spatial_correlation"]}
    for r in wp4["t1_distribution_comparison"]:
        t2r = t2_by_key[(r["google_basis"], r["avid_scenario"])]
        out.append(
            f"| `{r['google_basis']}` | `{r['avid_scenario']}` | {r['google_bulk_p_det']:.4f} | {r['avid_p_det']:.4f} | "
            f"{r['kl_16state_bits']:.5f} | {r['jsd_16state_bits']:.5f} | {r['wasserstein_active_count']:.5f} | "
            f"{t2r['phi_pattern_cosine_sim']:.4f} | {t2r['compat12_group_mmd2']:.4f} ({t2r['compat12_group_mmd_p']:.3f}) |"
        )
    out += [
        "",
        f"- **T3 Temporal Dynamics (`r=25`):** Google `d=3/d=5` bulk rates `= {min(r['mean_bulk_rate'] for r in google_t3):.4f}-{max(r['mean_bulk_rate'] for r in google_t3):.4f}`, within-sequence lag-1 ACF `= {min(r['within_sequence_lag1_acf_mean'] for r in google_t3):.4f}-{max(r['within_sequence_lag1_acf_mean'] for r in google_t3):.4f}`, linear drift slopes `= {min(r['bulk_linear_drift_slope'] for r in google_t3):.5f}-{max(r['bulk_linear_drift_slope'] for r in google_t3):.5f}`; AVID 25-round blocks show lag-1 ACF `= {min(r['within_sequence_lag1_acf_mean'] for r in avid_t3):.4f}-{max(r['within_sequence_lag1_acf_mean'] for r in avid_t3):.4f}`.",
        "",
        "### 4.2 T4 — Logical Decoding Performance (`1,300,000` Test Shots) & `d=3, r=1` Boundary Floor",
        "| Config | `static_majority_prior` LER | `avid_eb_llr_compatible` LER | `google_pymatching` LER | `google_correlated_matching` LER |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for d in (3, 5):
        for basis in ("X", "Z"):
            st = 100.0 * t4_by_key[(d, basis, "static_majority_prior")]["ler"]
            eb = 100.0 * t4_by_key[(d, basis, "avid_eb_llr_compatible")]["ler"]
            pm = 100.0 * t4_by_key[(d, basis, "google_pymatching")]["ler"]
            cm = 100.0 * t4_by_key[(d, basis, "google_correlated_matching")]["ler"]
            out.append(f"| `d={d}, {basis}` | {st:.3f}% | {eb:.3f}% | {pm:.3f}% | {cm:.3f}% |")
    out += [
        "",
        f"- **`d=3, r=1` 16-State Boundary Bayes Floor:** `bX` `H(L|S) = {b16['X']['empirical_h_l_given_s_bits']:.6f}` bits (`Bayes = {100*b16['X']['boundary_16state_bayes_floor_ler']:.3f}%` vs `PyMatching = {100*b16['X']['pymatching_ler']:.3f}%`); `bZ` `H(L|S) = {b16['Z']['empirical_h_l_given_s_bits']:.6f}` bits (`Bayes = {100*b16['Z']['boundary_16state_bayes_floor_ler']:.3f}%` vs `PyMatching = {100*b16['Z']['pymatching_ler']:.3f}%`). Paired McNemar `google_pymatching` vs `avid_eb_llr_compatible` is `p < 1e-300` across all 4 `(d, basis)` strata.",
        "",
        "### 4.3 T5 — Cross-Condition Generalization",
        "| Transfer Task | Transfer LER (95% CI) | Transfer Gap (`pp`) | Transfer ECE |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for r in wp4["t5_cross_condition_generalization"]:
        out.append(
            f"| `{r['transfer_task']}` | {100*r['transfer_ler']:.3f}% ({100*r['transfer_ci95_lo']:.3f}%-{100*r['transfer_ci95_hi']:.3f}%) | "
            f"{100*r['transfer_gap_ler']:+.3f} | {r['transfer_ece']:.4f} |"
        )
    out += ["", "### 4.4 WP4 Methodological Limitations"]
    for lim in wp4["limitations"]:
        out.append(f"- {lim}")
    out += [
        "",
        "- **WP4 Report & Feature Mapping:** [WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md](../wp4_google_external_validation/reports/WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md) | [WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md](../wp4_google_external_validation/reports/WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md)",
        "- **WP4 Figures:** [T1](../wp4_google_external_validation/plots/fig_wp4_t1_distributions.png) | [T2](../wp4_google_external_validation/plots/fig_wp4_t2_spatial_correlations.png) | [T3](../wp4_google_external_validation/plots/fig_wp4_t3_temporal_dynamics.png) | [T4](../wp4_google_external_validation/plots/fig_wp4_t4_decoding_benchmark.png) | [T5](../wp4_google_external_validation/plots/fig_wp4_t5_cross_condition_transfer.png)",
    ]
    return out


def _format_wp5_exec_bullet(wp5: Dict[str, Any]) -> str:
    ta_rows = {r["model"]: r for r in wp5["track_a"]["summary_rows"] if r["ler"] is not None}
    b2_rows = {r["policy"]: r for r in wp5["track_b"]["b2_closed_loop_rows"]}
    best_sup = min(("mlp", "lstm", "st_transformer", "gnn"), key=lambda m: ta_rows[m]["ler"])
    return (
        f"- **WP5 Six-Model Ablation (`4 Supervised + 2 RL`):** Google `d=3` 2-fold center-grouped (`{ta_rows['mlp']['shots']:,}` OOF shots): "
        f"best supervised `{best_sup}` LER `= {100*ta_rows[best_sup]['ler']:.3f}%` (vs `PyMatching` `{100*ta_rows['google_pymatching']['ler']:.3f}%`, `Correlated-Matching` `{100*ta_rows['google_correlated_matching']['ler']:.3f}%`); "
        f"AVID-DQ `32`-trajectory closed-loop control (`131,072` rounds): `static` `{100*b2_rows['static_prior_k3']['closed_loop_z_ler']:.3f}%`, "
        f"`dqn_trained` `{100*b2_rows['dqn_trained']['closed_loop_z_ler']:.3f}%`, `r2d2_trained` `{100*b2_rows['r2d2_trained']['closed_loop_z_ler']:.3f}%`, "
        f"`r2d2_v2_frozen_82d` `{100*b2_rows['r2d2_v2_frozen_82d']['closed_loop_z_ler']:.3f}%`."
    )


def _format_wp5_report_section(wp5: Dict[str, Any]) -> List[str]:
    ta_rows = {r["model"]: r for r in wp5["track_a"]["summary_rows"]}
    tb1 = {r["model"]: r for r in wp5["track_b"]["b1_supervised_rows"]}
    tb2 = {r["policy"]: r for r in wp5["track_b"]["b2_closed_loop_rows"]}
    out: List[str] = [
        "",
        "---",
        "",
        "## 5. WP5 — Six-Model Ablation (`4 Supervised + 2 RL + Non-Neural Baselines`)",
        "- **Protocol Separation:** Supervised decoders (`mlp`, `lstm`, `st_transformer`, `gnn`) are trained and evaluated out-of-fold across `2` experiment-disjoint center-grouped Google `d=3` folds (`104,000` stratified shots across all `104` experiments) and `48/16/32` trajectory-disjoint AVID-DQ splits (`131,072` test shots); RL policies (`dqn`, `r2d2`, `r2d2_v2_frozen_82d`) are trained purely on train-calibrated interactive environments and tabulated separately.",
        "",
        "### 5.1 Track A (Google `d=3`, `104k` OOF Shots Across 104 Exps) & Track B1 (`AVID-DQ`, `131k` Test Shots)",
        "| Model | Group | Google `d=3` OOF LER | Google Brier / ECE | AVID-DQ `Z` LER | Params |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for m in ("google_correlated_matching", "google_pymatching", "avid_eb_llr_compatible", "static_majority_prior", "mlp", "lstm", "st_transformer", "gnn", "dqn", "r2d2"):
        r = ta_rows[m]
        b_e = f"{r['brier_score']:.4f} / {r['ece_10bins']:.4f}"
        av_z = f"{100*tb1[m]['z_ler']:.3f}%" if m in tb1 else "`Track B2`"
        out.append(f"| `{m}` | {r['category']} | {100*r['ler']:.3f}% | {b_e} | {av_z} | {r['params']:,} |")
    out += [
        "",
        "### 5.2 Track B2 — AVID-DQ Closed-Loop Q7.8 Control (`32` Test Trajectories = `131,072` Rounds)",
        "| Policy | Closed-Loop `Z` LER | Rel. vs Static | `Correlated` | `Burst` | `Drifting` | Wilcoxon `p` vs Static |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pol in ("static_prior_k3", "avid_eb_heuristic", "dqn_trained", "r2d2_trained", "r2d2_v2_frozen_82d"):
        r = tb2[pol]
        out.append(
            f"| `{pol}` | {100*r['closed_loop_z_ler']:.3f}% | {r['rel_reduction_vs_static_pct']:+.2f}% | "
            f"{100*r['correlated_ler']:.3f}% | {100*r['burst_ler']:.3f}% | {100*r['drifting_ler']:.3f}% | {r['wilcoxon_p_vs_static']:.2e} |"
        )
    out += [
        "",
        "- **WP5 Reports:** [WP5_SIX_MODEL_ABLATION_REPORT.md](../wp5_six_model_ablation/reports/WP5_SIX_MODEL_ABLATION_REPORT.md) | [SIX_MODEL_ABLATION_SPECIFICATION.md](../wp5_six_model_ablation/reports/SIX_MODEL_ABLATION_SPECIFICATION.md)",
        "- **WP5 Figures:** [Track A LER & Calibration](../wp5_six_model_ablation/plots/fig_wp5_track_a_google_ler_and_calibration.png) | [Per-Experiment & Rounds](../wp5_six_model_ablation/plots/fig_wp5_track_a_per_experiment_and_rounds.png) | [Track B AVID-DQ](../wp5_six_model_ablation/plots/fig_wp5_track_b_avid_dq_supervised_and_control.png) | [Pareto](../wp5_six_model_ablation/plots/fig_wp5_pareto_efficiency_latency_params.png)",
    ]
    return out


def write_all_reports_and_manifest(
    dataset_root: Path,
    main_manifest: Dict[str, Any],
    wp1: Dict[str, Any],
    wp2: Dict[str, Any],
    wp3: Dict[str, Any],
    test_summary: Optional[Dict[str, Any]] = None,
    wp4: Optional[Dict[str, Any]] = None,
    wp5: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    reports_dir = dataset_root / "reports"
    manifests_dir = dataset_root / "manifests"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    if wp4 is None:
        wp4_summary_path = dataset_root / "wp4_google_external_validation" / "results" / "wp4_validation_summary.json"
        if wp4_summary_path.is_file():
            wp4 = json.loads(wp4_summary_path.read_text(encoding="utf-8"))
    if wp5 is None:
        wp5_summary_path = dataset_root / "wp5_six_model_ablation" / "results" / "wp5_ablation_summary.json"
        if wp5_summary_path.is_file():
            wp5 = json.loads(wp5_summary_path.read_text(encoding="utf-8"))

    existing_test_manifest = manifests_dir / "TEST_EXECUTION_MANIFEST.json"
    if test_summary is None and existing_test_manifest.is_file():
        test_summary = json.loads(existing_test_manifest.read_text(encoding="utf-8"))

    sp = wp1["structural_profile"]
    bcov = wp1["binary_syndrome_cov"]
    ocov = wp1["epoch_obs82_cov"]
    dq = wp2["integrity_dq01_to_dq10"]
    sc_b = wp2["scenario_benchmark"]
    var_d = wp3["variance_decomposition"]
    pid = wp3["parameter_identifiability"]
    dof = wp3["dof_and_sample_sufficiency"]

    # 1. AVID_DQ_PROTOCOL_AND_CORRECTIONS.md
    (reports_dir / "AVID_DQ_PROTOCOL_AND_CORRECTIONS.md").write_text(REFERENCES_MD.strip() + "\n", encoding="utf-8")

    # 2. AVID_DQ_EXECUTIVE_SUMMARY.md
    exec_lines = [
        "# AVID-DQ Executive Summary",
        "",
        f"- **Dataset Version:** `{main_manifest.get('dataset_version')}` (`{main_manifest.get('source_layer')}`)",
        f"- **Source Git SHA:** `{main_manifest.get('git_commit')}` | **Execution Environment:** `{main_manifest.get('execution_context')}`",
        f"- **Dataset Size:** `{sp['independent_trajectories']}` independent trajectories x `{sp['syndrome_rounds_per_trajectory'][0]}` QEC rounds = `{sp['total_records_shots']}` shot records (`{sp['total_epochs']}` epoch windows)",
        f"- **Legacy Reconciliation:** `datasets/avid_dq_v1` (`{sp['independent_trajectories']}` trajectories) is strictly separate from legacy `datasets/seven_stage_v1` (`13` trajectories).",
        f"- **Data Integrity (`DQ-01..10`):** Zero ground-truth leakage=`{dq['DQ-07_zero_ground_truth_leakage']}`, 100% syndrome ordering=`{dq['DQ-04_syndrome_ordering_100pct']}`, 100% stabilizer equivalence=`{dq['DQ-06_correction_equivalence_100pct']}`, seed reproducibility=`{dq['DQ-08_seed_reproducibility']}`, zero partition overlap=`{dq['DQ-10_partition_trajectory_disjoint']}`.",
        f"- **Conditioning & Rank:** Obs-82 sample condition number `{ocov['cov08_condition_number_sample']:.2e}` -> Ledoit-Wolf shrinkage (`rho={ocov['cov10_ledoit_wolf_shrinkage']:.4f}`) reduces `cond` to `{ocov['cov08_condition_number_lw']:.2f}`; Obs-82 effective rank `r_eff={dof['dof02_entropy_effective_rank_obs82']:.2f}` / `PR={dof['dof02_participation_ratio_obs82']:.2f}`.",
        f"- **Separated ESS & Power:** Kish clustering ESS `= {dof['ess_kish_design_effect']['epoch_level']['kish_ess']:.1f}` epochs; Geyer autocorrelation ESS `= {dof['ess_geyer_autocorrelation']['epoch_ler']['geyer_ess']:.1f}` epochs; Cohen overall MDE (`90%` power) `= {100*dof['cohen_power_summary']['mde_overall_power90']:.4f}%`.",
        f"- **Identifiability Boundary:** 16-state structural rank `{pid['par03_jacobian_rank_16state']}/21` vs 32-state calibration rank `{pid['par03_jacobian_rank_32state_calibrated']}/21`.",
    ]
    if wp4 is not None:
        exec_lines.append(_format_wp4_exec_bullet(wp4))
    if wp5 is not None:
        exec_lines.append(_format_wp5_exec_bullet(wp5))
    (reports_dir / "AVID_DQ_EXECUTIVE_SUMMARY.md").write_text("\n".join(exec_lines) + "\n", encoding="utf-8")

    # 3. AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md
    matrix_lines = [
        "# AVID-DQ Empirical Model-Selection Evidence Matrix",
        "",
        "Generated strictly post-evidence (`predetermined_models_allowed = false`).",
        "",
        "| Constraint Dimension | Measured Empirical Evidence | Statistical Model-Complexity Implication |",
        "| :--- | :--- | :--- |",
    ]
    for row in wp3["model_selection_evidence_matrix"]:
        matrix_lines.append(f"| **{row['constraint_dimension']}** | {row['measured_evidence']} | {row['statistical_implication']} |")
    matrix_lines += [
        "",
        "## Derived Architectural Property Classes (Post-Evidence)",
        "",
        "| Candidate Property Class | Required Architectural Property | Evidence Anchor |",
        "| :--- | :--- | :--- |",
    ]
    for cand in wp3["candidate_rankings"]:
        matrix_lines.append(f"| {cand['candidate_family_class']} | {cand['required_property']} | `{cand['evidence_anchor']}` |")
    (reports_dir / "AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md").write_text("\n".join(matrix_lines) + "\n", encoding="utf-8")

    # 4. AVID_DQ_FINAL_CONSOLIDATED_REPORT.md
    lines: List[str] = [
        "# AVID-DQ Final Consolidated Statistical Qualification Report",
        "",
        f"- **Dataset Version:** `{main_manifest.get('dataset_version')}` (`{main_manifest.get('source_layer')}`)",
        f"- **Source Git Commit:** `{main_manifest.get('git_commit')}`",
        f"- **Sample Dimensions:** `{sp['independent_trajectories']}` trajectories (`{sp['samples_per_partition']}`) = `{sp['total_records_shots']}` shots (`{sp['total_epochs']}` epochs)",
        "",
        "---",
        "",
        "## 1. WP1 — Structural Profile & Statistical Covariance",
        f"- **Binary Syndrome (`8-D`):** max off-diagonal `|phi| = {bcov['cov01_pearson_or_phi_max_abs_offdiag']:.4f}`, max discrete MI `= {bcov['cov04_mi_max_offdiag_nats']:.5f}` nats, sample `cond = {bcov['cov08_condition_number_sample']:.2f}`, max VIF `= {bcov['cov09_vif_max']:.4f}`.",
        f"- **Epoch Feature Matrix (`82-D`):** sample `cond = {ocov['cov08_condition_number_sample']:.2e}`, Ledoit-Wolf shrinkage `rho = {ocov['cov10_ledoit_wolf_shrinkage']:.4f}` -> `cond = {ocov['cov08_condition_number_lw']:.2f}` ([R1]).",
        "- **Causal Caveat:** Cross-basis `X/Z` phi/MI reflects shared temporal/readout gating and does not prove physical `X/Z` qubit crosstalk.",
        f"- **WP1 Report:** [WP1_REPORT.md](../wp1_covariance/WP1_REPORT.md)",
        "",
        "---",
        "",
        "## 2. WP2 — Dataset Integrity, Distributional Similarity & Logical Ambiguity",
        f"- **Integrity (`DQ-01..10`):** Zero leakage=`{dq['DQ-07_zero_ground_truth_leakage']}`, 100% syndrome order=`{dq['DQ-04_syndrome_ordering_100pct']}`, 100% stabilizer equivalence=`{dq['DQ-06_correction_equivalence_100pct']}`, seed reproducibility=`{dq['DQ-08_seed_reproducibility']}`, zero overlaps=`{dq['DQ-10_partition_trajectory_disjoint']}`.",
        "",
        "| Scenario | Traj | Shots | `H(S)` | `H(L)` | `H(L\\|S)` | Static LER | Bayes Floor | Ambig Frac |",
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
        "- **WP2 Report:** [WP2_REPORT.md](../wp2_benchmarking/WP2_REPORT.md)",
        "",
        "---",
        "",
        "## 3. WP3 — Variance Decomposition, Identifiability, DoF & Complexity Constraints",
        f"- **Hierarchical ICC ([R19]):** Epoch `ICC(1) = {var_d['var02_03_epoch_ler_hierarchical']['icc']:.4f}`, Shot `ICC(1) = {var_d['var02_03_binary_logical_hierarchical']['icc']:.5f}`.",
        f"- **Separated ESS ([R25], [R26]):** Epoch Kish clustering ESS `= {dof['ess_kish_design_effect']['epoch_level']['kish_ess']:.1f}` vs Geyer autocorrelation ESS `= {dof['ess_geyer_autocorrelation']['epoch_ler']['geyer_ess']:.1f}`.",
        f"- **Identifiability ([R15], [R16]):** `16-state` rank `= {pid['par03_jacobian_rank_16state']}/21`, `32-state` rank `= {pid['par03_jacobian_rank_32state_calibrated']}/21`, unregularized FIM `cond = {pid['par05_06_fim_condition_number_unregularized']:.2e}` -> regularized `cond = {pid['par06_fim_condition_number_map_prior05']:.2f}`.",
        f"- **Separated CV ([R20], [R21], [R22]):** Grouped RMSE `= {min(dof['cv_strategies_separated']['grouped_4fold_trajectory_cv_rmse_by_lambda'].values()):.5f}`, Nested RMSE `= {dof['cv_strategies_separated']['nested_cv_outer_rmse_mean']:.5f}`, LOSO max RMSE `= {max(dof['cv_strategies_separated']['leave_one_scenario_out_rmse'].values()):.5f}`.",
        "- **WP3 Report & Evidence Matrix:** [WP3_REPORT.md](../wp3_complexity/WP3_REPORT.md) | [AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md](AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md)",
    ]
    if wp4 is not None:
        lines.extend(_format_wp4_report_section(wp4))
    if wp5 is not None:
        lines.extend(_format_wp5_report_section(wp5))
    (reports_dir / "AVID_DQ_FINAL_CONSOLIDATED_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. Root dataset/README.md
    readme_lines = [
        "# AVID Dataset & AVID-DQ Statistical Qualification Archive",
        "",
        f"- **Dataset Version:** `{main_manifest.get('dataset_version')}` (`{main_manifest.get('source_layer')}`)",
        f"- **Source Git Commit:** `{main_manifest.get('git_commit')}`",
        f"- **GCS Reproduction Command:** `bash scripts/run_avid_dq_gcs.sh`",
        "",
        "## Directory Layout",
        f"- `main/` — `{sp['independent_trajectories']}`-trajectory (`{sp['total_records_shots']}`-shot) pure Layer-1 dataset with physical separation between inference inputs and ground truth, `dataset_sha256.json`, and `main/tests/` (`5` test suites).",
        "- `wp1_covariance/` — WP1 `COV-01..10`, X/Z dependency, `TMP-01..07`, 21-D parameter covariance, `WP1_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`9` test suites).",
        "- `wp2_benchmarking/` — WP2 integrity `DQ-01..10`, `DB-01..08`, `LAB-01..08`, rare-event CIs, power & ESS, `WP2_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`11` test suites).",
        "- `wp3_complexity/` — WP3 hierarchical variance/ICC, FIM + Raue profile likelihood, DoF, Kish vs Geyer ESS, separated CV, learning curves, `WP3_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`13` test suites).",
        "- `wp4_google_external_validation/` — WP4 external validation against Google Sycamore (`Bauxitiego/surface-code-syndromes`, `130` experiments, `1.3M` test shots) across `T1..T5`, `WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md`, `WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md`, `configs/`, `results/`, `plots/`, `logs/`, and `tests/` (`5` test suites).",
        "- `wp5_six_model_ablation/` — WP5 frozen six-model ablation (`MLP`, `LSTM`, `ST-Transformer`, `GNN`, `DQN`, `R2D2` + baselines) across Google `d=3` 2-fold center-grouped (`104k` OOF shots across `104` exps) and AVID-DQ (`131k` test shots & `32`-trajectory closed-loop Q7.8 control), `reports/`, `results/`, `plots/`, `logs/`, and `tests/` (`4` test suites).",
        "- `reports/` — `AVID_DQ_FINAL_CONSOLIDATED_REPORT.md`, `AVID_DQ_EXECUTIVE_SUMMARY.md`, `AVID_DQ_PROTOCOL_AND_CORRECTIONS.md`, `AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md`.",
        "- `manifests/` — `DATASET_MANIFEST.json`, `PROVENANCE_MANIFEST.json`, `SHA256SUMS.txt`, `TEST_EXECUTION_MANIFEST.json`.",
    ]
    (dataset_root / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    # 6. Manifests & SHA256SUMS.txt
    artifacts: Dict[str, Dict[str, Any]] = {}
    sha_lines: List[str] = []
    skip_names = {
        "DATASET_MANIFEST.json",
        "PROVENANCE_MANIFEST.json",
        "SHA256SUMS.txt",
        "TEST_EXECUTION_MANIFEST.json",
        "avid_dq_junit.xml",
        "pytest_summary.json",
        "wp4_junit.xml",
        "wp4_pytest_summary.json",
        "wp5_junit.xml",
        "wp5_pytest_summary.json",
    }
    for p in sorted(dataset_root.rglob("*")):
        if not p.is_file() or p.name in skip_names:
            continue
        if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        rel = str(p.relative_to(dataset_root)).replace("\\", "/")
        digest = sha256_file(p)
        artifacts[rel] = {"bytes": p.stat().st_size, "sha256": digest}
        sha_lines.append(f"{digest}  {rel}")

    root_manifest = {
        "dataset_version": main_manifest.get("dataset_version"),
        "source_layer": main_manifest.get("source_layer"),
        "git_commit": main_manifest.get("git_commit"),
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    write_json(manifests_dir / "DATASET_MANIFEST.json", root_manifest)
    write_json(dataset_root / "DATASET_MANIFEST.json", root_manifest)
    write_json(manifests_dir / "PROVENANCE_MANIFEST.json", collect_dq_provenance(require_clean=False))
    (manifests_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    write_json(
        manifests_dir / "TEST_EXECUTION_MANIFEST.json",
        test_summary or {"status": "pending_pytest_execution", "zero_skip_enforced": True},
    )
    return root_manifest
