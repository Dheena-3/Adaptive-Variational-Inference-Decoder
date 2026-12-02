# AVID Statistical Analysis Report

- **Source Git SHA:** `d48edc9765ec378e1796a1b147cd3889f64154f8`
- **Inferential Unit:** Independent simulated trajectories (`matched_units == independent_units`), never individual shots.
- **Primary Inferential CI:** Trajectory-level BCa bootstrap (`10,000` resamples, `seed=2026`).
- **Paired Hypothesis Test:** Two-sided Wilcoxon signed-rank test (no silent substitution by Student-t).
- **Descriptive Pooled Interval:** Shot-level Clopper-Pearson binomial CI (explicitly labeled as descriptive under independence).

## Comparison Table

| Experiment | Comparison | Family | N (Matched) | Ctrl LER | Treat LER | Diff (T-C) | Rel Red (%) | BCa 95% CI (T-C) | Test | Raw p | Holm p |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| EXP-02 | C2_vs_C0 | primary_adaptation | 16 | 0.10324 | 0.06094 | -0.04230 | +40.97% | [-0.04620, -0.03830] | wilcoxon_signed_rank (ok) | 0.000031 | 0.000153 |
| EXP-03_corr_12 | C2_vs_C0 | primary_adaptation | 12 | 0.13281 | 0.05697 | -0.07585 | +57.11% | [-0.08504, -0.06307] | wilcoxon_signed_rank (ok) | 0.000488 | 0.001740 |
| EXP-04 | C2_vs_C0 | primary_adaptation | 12 | 0.13550 | 0.10693 | -0.02856 | +21.08% | [-0.03507, -0.02051] | wilcoxon_signed_rank (ok) | 0.000488 | 0.001740 |
| EXP-06 | C2_vs_C0 | primary_adaptation | 16 | 0.15320 | 0.05194 | -0.10126 | +66.10% | [-0.10608, -0.09564] | wilcoxon_signed_rank (ok) | 0.000435 | 0.001740 |
| EXP-08 | C2_vs_C0 | primary_adaptation | 12 | 0.07129 | 0.06961 | -0.00168 | +2.36% | [-0.00586, +0.00076] | wilcoxon_signed_rank (ok) | 0.621094 | 0.621094 |
| EXP-05_shots_64 | C2_vs_C0 | calibration_budget | 12 | 0.15356 | 0.08797 | -0.06559 | +42.71% | [-0.07358, -0.05859] | wilcoxon_signed_rank (ok) | 0.000488 | 0.002441 |
| EXP-05_shots_128 | C2_vs_C0 | calibration_budget | 12 | 0.15356 | 0.06909 | -0.08447 | +55.01% | [-0.09701, -0.06957] | wilcoxon_signed_rank (ok) | 0.000488 | 0.002441 |
| EXP-05_shots_256 | C2_vs_C0 | calibration_budget | 12 | 0.15356 | 0.05697 | -0.09660 | +62.90% | [-0.10571, -0.07544] | wilcoxon_signed_rank (ok) | 0.000488 | 0.002441 |
| EXP-05_shots_512 | C2_vs_C0 | calibration_budget | 12 | 0.15356 | 0.04989 | -0.10368 | +67.51% | [-0.10872, -0.09896] | wilcoxon_signed_rank (ok) | 0.000488 | 0.002441 |
| EXP-05_shots_1024 | C2_vs_C0 | calibration_budget | 12 | 0.15356 | 0.05013 | -0.10343 | +67.36% | [-0.10921, -0.09823] | wilcoxon_signed_rank (ok) | 0.000488 | 0.002441 |
| EXP-01 | C2_vs_C0 | secondary_comparisons | 12 | 0.02946 | 0.02946 | +0.00000 | +0.00% | [+0.00000, +0.00000] | wilcoxon_signed_rank (all_zero_differences) | 1.000000 | exploratory |
| EXP-01 | C1_vs_C0 | secondary_comparisons | 12 | 0.02946 | 0.02946 | +0.00000 | +0.00% | [+0.00000, +0.00000] | wilcoxon_signed_rank (all_zero_differences) | 1.000000 | exploratory |
| EXP-02 | C1_vs_C0 | secondary_comparisons | 16 | 0.10324 | 0.06049 | -0.04276 | +41.41% | [-0.04694, -0.03826] | wilcoxon_signed_rank (ok) | 0.000437 | exploratory |
| EXP-02 | C2_vs_C1 | secondary_comparisons | 16 | 0.06049 | 0.06094 | +0.00046 | -0.76% | [-0.00043, +0.00211] | wilcoxon_signed_rank_exact (small_nonzero_sample_exact) | 0.625000 | exploratory |
| EXP-03_corr_04 | C2_vs_C0 | secondary_comparisons | 12 | 0.06657 | 0.06047 | -0.00610 | +9.17% | [-0.01365, +0.00236] | wilcoxon_signed_rank (ok) | 0.157715 | exploratory |
| EXP-03_corr_08 | C2_vs_C0 | secondary_comparisons | 12 | 0.09969 | 0.05111 | -0.04858 | +48.73% | [-0.05542, -0.04102] | wilcoxon_signed_rank (ok) | 0.000488 | exploratory |
| EXP-03_corr_16 | C2_vs_C0 | secondary_comparisons | 12 | 0.16838 | 0.06502 | -0.10335 | +61.38% | [-0.11735, -0.08439] | wilcoxon_signed_rank (ok) | 0.000488 | exploratory |
| EXP-04 | C2_vs_C1 | secondary_comparisons | 12 | 0.11572 | 0.10693 | -0.00879 | +7.59% | [-0.01546, -0.00024] | wilcoxon_signed_rank (ok) | 0.045898 | exploratory |
| EXP-05_shots_0 | C2_vs_C0 | secondary_comparisons | 12 | 0.15356 | 0.10881 | -0.04476 | +29.15% | [-0.05265, -0.02443] | wilcoxon_signed_rank (ok) | 0.000977 | exploratory |
| EXP-06 | C1_vs_C0 | secondary_comparisons | 16 | 0.15320 | 0.10065 | -0.05255 | +34.30% | [-0.06219, -0.04407] | wilcoxon_signed_rank (ok) | 0.000435 | exploratory |
| EXP-06 | C2_vs_C1 | secondary_comparisons | 16 | 0.10065 | 0.05194 | -0.04871 | +48.39% | [-0.05768, -0.03784] | wilcoxon_signed_rank (ok) | 0.000648 | exploratory |
| EXP-06 | C2_vs_V1 | secondary_comparisons | 16 | 0.15320 | 0.05194 | -0.10126 | +66.10% | [-0.10608, -0.09564] | wilcoxon_signed_rank (ok) | 0.000435 | exploratory |
| EXP-06 | C2_vs_Oracle | secondary_comparisons | 16 | 0.05511 | 0.05194 | -0.00317 | +5.76% | [-0.00507, +0.00084] | wilcoxon_signed_rank (ok) | 0.010359 | exploratory |
| EXP-09 | C2_vs_C0 | secondary_comparisons | 12 | 0.02474 | 0.02474 | +0.00000 | +0.00% | [+0.00000, +0.00000] | wilcoxon_signed_rank (all_zero_differences) | 1.000000 | exploratory |
| EXP-10 | C2_vs_C0 | secondary_comparisons | 12 | 0.07145 | 0.07145 | +0.00000 | +0.00% | [+0.00000, +0.00000] | wilcoxon_signed_rank (all_zero_differences) | 1.000000 | exploratory |
| EXP-11 | C2_vs_C0 | secondary_comparisons | 8 | 0.09198 | 0.05328 | -0.03870 | +42.07% | [-0.04184, -0.03467] | wilcoxon_signed_rank (ok) | 0.007812 | exploratory |

## Hypothesis Families

- **`primary_adaptation`**: method=`holm_bonferroni`, m=`5`, exploratory=`False`
- **`calibration_budget`**: method=`holm_bonferroni`, m=`5`, exploratory=`False`
- **`secondary_comparisons`**: method=`exploratory_unadjusted_or_secondary`, m=`16`, exploratory=`True`
