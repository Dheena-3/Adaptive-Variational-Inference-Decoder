# AVID Statistical Analysis Report

- **Source Git SHA:** `28de0edfb07542a23637f40cc0284988b07c925a`
- **Inferential Unit:** Independent simulated trajectories (`matched_units == independent_units`), never individual shots.
- **Primary Inferential CI:** Trajectory-level BCa bootstrap (`10,000` resamples, `seed=2026`).
- **Paired Hypothesis Test:** Two-sided Wilcoxon signed-rank test (no silent substitution by Student-t).
- **Descriptive Pooled Interval:** Shot-level Clopper-Pearson binomial CI (explicitly labeled as descriptive under independence).

## Comparison Table

| Experiment | Comparison | Family | N (Matched) | Ctrl LER | Treat LER | Diff (T-C) | Rel Red (%) | BCa 95% CI (T-C) | Test | Raw p | Holm p |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| EXP-02 | C2_vs_C0 | primary_adaptation | 32 | 0.10078 | 0.05459 | -0.04620 | +45.84% | [-0.04856, -0.04339] | wilcoxon_signed_rank (ok) | 0.000001 | 0.000005 |
| EXP-03_corr_12 | C2_vs_C0 | primary_adaptation | 24 | 0.13314 | 0.05359 | -0.07955 | +59.75% | [-0.08297, -0.07484] | wilcoxon_signed_rank (ok) | 0.000018 | 0.000072 |
| EXP-04 | C2_vs_C0 | primary_adaptation | 24 | 0.13104 | 0.10339 | -0.02765 | +21.10% | [-0.03027, -0.02448] | wilcoxon_signed_rank (ok) | 0.000018 | 0.000072 |
| EXP-06 | C2_vs_C0 | primary_adaptation | 32 | 0.15186 | 0.05295 | -0.09891 | +65.13% | [-0.10135, -0.09659] | wilcoxon_signed_rank (ok) | 0.000001 | 0.000005 |
| EXP-08 | C2_vs_C0 | primary_adaptation | 24 | 0.07448 | 0.06132 | -0.01316 | +17.67% | [-0.01674, -0.00958] | wilcoxon_signed_rank (ok) | 0.000022 | 0.000072 |
| EXP-11 | C2_vs_C0 | primary_adaptation | 24 | 0.09269 | 0.05342 | -0.03927 | +42.36% | [-0.04057, -0.03778] | wilcoxon_signed_rank (ok) | 0.000018 | 0.000072 |
| EXP-05_shots_64 | C2_vs_C0 | calibration_budget | 24 | 0.15102 | 0.06753 | -0.08350 | +55.29% | [-0.08789, -0.07905] | wilcoxon_signed_rank (ok) | 0.000018 | 0.000091 |
| EXP-05_shots_128 | C2_vs_C0 | calibration_budget | 24 | 0.15102 | 0.05611 | -0.09491 | +62.85% | [-0.10004, -0.08905] | wilcoxon_signed_rank (ok) | 0.000018 | 0.000091 |
| EXP-05_shots_256 | C2_vs_C0 | calibration_budget | 24 | 0.15102 | 0.05227 | -0.09875 | +65.39% | [-0.10248, -0.09279] | wilcoxon_signed_rank (ok) | 0.000018 | 0.000091 |
| EXP-05_shots_512 | C2_vs_C0 | calibration_budget | 24 | 0.15102 | 0.04869 | -0.10234 | +67.76% | [-0.10529, -0.09939] | wilcoxon_signed_rank (ok) | 0.000018 | 0.000091 |
| EXP-05_shots_1024 | C2_vs_C0 | calibration_budget | 24 | 0.15102 | 0.04881 | -0.10221 | +67.68% | [-0.10529, -0.09910] | wilcoxon_signed_rank (ok) | 0.000018 | 0.000091 |
| EXP-01 | C2_vs_C0 | secondary_comparisons | 24 | 0.02970 | 0.02970 | +0.00000 | +0.00% | [+0.00000, +0.00000] | wilcoxon_signed_rank (all_zero_differences) | 1.000000 | exploratory |
| EXP-01 | C1_vs_C0 | secondary_comparisons | 24 | 0.02970 | 0.02970 | +0.00000 | +0.00% | [+0.00000, +0.00000] | wilcoxon_signed_rank (all_zero_differences) | 1.000000 | exploratory |
| EXP-02 | C1_vs_C0 | secondary_comparisons | 32 | 0.10078 | 0.05449 | -0.04630 | +45.93% | [-0.04861, -0.04356] | wilcoxon_signed_rank (ok) | 0.000001 | exploratory |
| EXP-02 | C2_vs_C1 | secondary_comparisons | 32 | 0.05449 | 0.05459 | +0.00010 | -0.18% | [-0.00060, +0.00060] | wilcoxon_signed_rank_exact (exact_tie_aware_permutation) | 0.640625 | exploratory |
| EXP-03_corr_04 | C2_vs_C0 | secondary_comparisons | 24 | 0.06665 | 0.05373 | -0.01292 | +19.38% | [-0.01491, -0.01086] | wilcoxon_signed_rank (ok) | 0.000018 | exploratory |
| EXP-03_corr_08 | C2_vs_C0 | secondary_comparisons | 24 | 0.09941 | 0.05074 | -0.04867 | +48.96% | [-0.05145, -0.04669] | wilcoxon_signed_rank (ok) | 0.000018 | exploratory |
| EXP-03_corr_16 | C2_vs_C0 | secondary_comparisons | 24 | 0.16789 | 0.05815 | -0.10974 | +65.37% | [-0.11440, -0.10384] | wilcoxon_signed_rank (ok) | 0.000018 | exploratory |
| EXP-04 | C2_vs_C1 | secondary_comparisons | 24 | 0.10675 | 0.10339 | -0.00336 | +3.14% | [-0.00551, -0.00106] | wilcoxon_signed_rank (ok) | 0.010542 | exploratory |
| EXP-05_shots_0 | C2_vs_C0 | secondary_comparisons | 24 | 0.15102 | 0.07741 | -0.07361 | +48.74% | [-0.07882, -0.06771] | wilcoxon_signed_rank (ok) | 0.000018 | exploratory |
| EXP-06 | C1_vs_C0 | secondary_comparisons | 32 | 0.15186 | 0.07756 | -0.07430 | +48.92% | [-0.07755, -0.07112] | wilcoxon_signed_rank (ok) | 0.000001 | exploratory |
| EXP-06 | C2_vs_C1 | secondary_comparisons | 32 | 0.07756 | 0.05295 | -0.02461 | +31.73% | [-0.02762, -0.02121] | wilcoxon_signed_rank (ok) | 0.000001 | exploratory |
| EXP-06 | C2_vs_V1 | secondary_comparisons | 32 | 0.15186 | 0.05295 | -0.09891 | +65.13% | [-0.10135, -0.09659] | wilcoxon_signed_rank (ok) | 0.000001 | exploratory |
| EXP-06 | C2_vs_Oracle | secondary_comparisons | 32 | 0.05536 | 0.05295 | -0.00241 | +4.36% | [-0.00357, -0.00012] | wilcoxon_signed_rank (ok) | 0.000860 | exploratory |
| EXP-09 | C2_vs_C0 | secondary_comparisons | 24 | 0.02403 | 0.02448 | +0.00045 | -1.86% | [+0.00016, +0.00092] | wilcoxon_signed_rank_exact (small_nonzero_sample_exact) | 0.062500 | exploratory |
| EXP-10 | C2_vs_C0 | secondary_comparisons | 24 | 0.06771 | 0.06771 | +0.00000 | +0.00% | [+0.00000, +0.00000] | wilcoxon_signed_rank (all_zero_differences) | 1.000000 | exploratory |

## Hypothesis Families

- **`primary_adaptation`**: method=`holm_bonferroni`, m=`6`, exploratory=`False`
- **`calibration_budget`**: method=`holm_bonferroni`, m=`5`, exploratory=`False`
- **`secondary_comparisons`**: method=`exploratory_unadjusted_or_secondary`, m=`15`, exploratory=`True`
