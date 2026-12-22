`bash run_scripts/run_all_tests.sh` -> Runs the full Dec 6 V2 13-stage pipeline, all Sachin V2 suites, and updates `V2-logs/`.
`bash run_scripts/run_unit_and_qemu_tests.sh` -> Runs repository validators, C++ baseline tests, Cortex-A9/ARM64 QEMU self-tests, and all 411 Python unit/math tests.
`bash run_scripts/run_rtl_tests.sh` -> Builds native Verilator RTL (`aa_qec_top` + `avid_cosim_bridge`) and runs standalone RTL + bridge transaction tests.
`bash run_scripts/run_scientific_campaign.sh` -> Runs the `EXP-01..EXP-11` paired scientific campaign and campaign statistical analyzer.
`bash run_scripts/run_s1_s8_protocol.sh` -> Runs the S1-S8 confirmatory statistical publication protocol (`N=48`, P1-P7) and plots `fig07`-`fig08`.
`bash run_scripts/run_groups_and_modular_suites.sh` -> Runs Group A/B/C/E/F/BM3/BM4 RTL verification (`fig01`-`fig06`) and modular suites (`00..15`).
`bash run_scripts/run_long_soak_31m.sh` -> Runs the 31-minute (`1860s`) closed-loop Verilator RTL + daemon soak and post-soak modular verification.
`bash run_scripts/run_sachin_v2_all.sh` -> Runs all V2 Sachin verification tests (`exact_model`, `selftest`, T1, T2 fixed, T3, T4, T5 RTL, F10, Task25, recheck) and generates plots.
`bash run_scripts/run_sachin_t1_alias_trap.sh` -> Runs Sachin V2 `T1` matched alias trap benchmark and renders its plot in `V2-logs/plots/`.
`bash run_scripts/run_sachin_t2_commit_delay.sh` -> Runs Sachin V2 `T2` commit delay vs window (`--expect fixed`) benchmark and renders its plot in `V2-logs/plots/`.
`bash run_scripts/run_sachin_t3_label_veto.sh` -> Runs Sachin V2 `T3` held-out calibration label veto benchmark (`G3`) and renders its plot in `V2-logs/plots/`.
`bash run_scripts/run_sachin_t4_truth_scoring.sh` -> Runs Sachin V2 `T4` sidecar truth scoring & fail-closed replay benchmark (`G2`) and renders its plot in `V2-logs/plots/`.
`bash run_scripts/run_sachin_t5_rtl_invariants.sh` -> Runs Sachin V2 `T5` native Verilator RTL invariants (`I1,I2,I3,I5,I6`) and renders its plot in `V2-logs/plots/`.
`bash run_scripts/run_sachin_f10_v2.sh` -> Runs Sachin V2 `F10` native Verilator closed-loop V2 82-D benchmark and renders its plot in `V2-logs/plots/`.
`bash run_scripts/run_sachin_task25_calibration.sh` -> Runs Sachin V2 `Task25` labeled calibration on/off batch and renders its plot in `V2-logs/plots/`.
`bash run_scripts/run_sachin_roadmap_recheck.sh` -> Runs Sachin V2 `R1/R2/R3/R7` bit-identical head-recheck comparison (`compare_head.py`) and renders its plot in `V2-logs/plots/`.
`bash run_scripts/collect_v2_logs_and_plots.sh` -> Collects all main Dec 6 V2 and Sachin V2 logs and 300-DPI plots into `V2-logs/`.
`bash run_scripts/run_g5_dual_repro.sh` -> Runs G5 sealed-seed dual clean-clone (`T1..T5`) matrix evaluation and verifies byte-identical `results.jsonl` SHA-256 hashes.
`bash run_scripts/run_avid_dq.sh` -> Runs the 31m pure Layer-1 96-trajectory AVID-DQ pipeline, WP1-WP3 suite, and all 43 pytest suites on GCS.
`bash run_scripts/run_wp4_google_validation.sh` -> Runs independent WP4 external validation tests T1-T5 comparing AVID-DQ against Google Sycamore on GCS.
`bash run_scripts/run_wp5_six_model_ablation.sh` -> Runs the frozen WP5 six-model ablation (4 supervised + 2 RL + baselines) on Google Sycamore d=3 and AVID-DQ on GCS.
`bash run_scripts/run_m2_principal_comparison.sh` -> Runs the single-command Week 3 matched decoder comparison (`static`, `joint_dp_proj`, `avid_r2d2`) with paired bootstrap 95% CIs and SHA-256 manifest.
