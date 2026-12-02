# Statistical Methods Specification

Implemented centrally in `research_tests/common/`:

- **Independent Experimental Unit:** Each full noise trajectory (`trajectory_id`), never correlated individual QEC rounds within a trajectory (`stats_utils.paired_ler_differences`, `paired_trials.align_paired_trial_records`).
- **Trajectory-Level Inferential CIs (`cluster_bootstrap.py`, `confidence_intervals.py`):** Genuine Bias-Corrected and Accelerated (BCa) cluster bootstrap (`10,000` trajectory resamples, fixed `seed=2026`, `confidence=0.95`) computed via jackknife acceleration and mid-tie bias correction, alongside percentile bootstrap and Student-t trajectory CIs.
- **Descriptive Pooled Intervals:** Shot-level Clopper-Pearson exact binomial bounds (`pooled_binomial_descriptive_ci`) are reported separately and explicitly labeled as descriptive under the shot-independence assumption.
- **Hypothesis Testing:** Two-sided Wilcoxon signed-rank test (`paired_wilcoxon`), with explicit handling of zero-difference (`all_zero_differences`) and small non-zero sample regimes, prohibiting silent substitution by Student-t tests.
- **Multiple Testing Control (`multiple_testing.py`):** Holm-Bonferroni step-down adjustment applied separately per declared family in `research_tests/configs/hypothesis_families.yaml`, isolating confirmatory families (`primary_adaptation`, `calibration_budget`) from `secondary_comparisons`.
