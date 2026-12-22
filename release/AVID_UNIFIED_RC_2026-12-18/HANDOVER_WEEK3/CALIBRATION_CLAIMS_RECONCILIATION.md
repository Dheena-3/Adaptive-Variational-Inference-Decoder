# Calibration Claims Reconciliation & Calibrated-vs-Uncalibrated R2D2 Regression (Week 3 / Item 4)

- **Git HEAD:** `a40941fde96eedadd2524625e9d9f4690bbe33eb` (original RC tag `AVID_UNIFIED_RC_2026-12-18` untouched)
- **Fresh Regression Source:** `HANDOVER_WEEK3/calibrated_r2d2_regression/results.jsonl` (`sha256: 0545ae17583fc98c07e4e39d065ee09f67bb5ad926ba49daab7224a371f40f7a`)
- **Simulator Mode:** `cpp_cycle_exact_reference_fallback` (simulation only; no physical FPGA/QPU claims)
- **Task 17 Archival Check:** **`0` matches** in tracked repository history — the label **"Task 17" is UNVERIFIED** (external task reference not present in `AVID_EPJ_Patches`). The table in Section 2 supplies the reproducible frozen-M2 **calibrated vs uncalibrated `avid_r2d2`** regression that satisfies the quantitative check.

## 1. Cross-Source Calibration Claim Matrix (Protocol & Baseline Attached)

| Claim | Source Run | Protocol & Baseline | Reported Effect | Status |
| :--- | :--- | :--- | :--- | :---: |
| Held-out pair gain (correlated_noise, no labels) | `Mode B vs D (5fb309c, project_pairs_summary_6rows.csv)` | 30 seeds 124815..124844, d=3, W=256, 4096 rounds, labels=0; baseline Mode B (no pair proj) | D=4.458822% vs B=8.636068% (-4.177246 pp [-4.357931, -4.001444]) | **VERIFIED** |
| Held-out pair gain (heldout_multi_pair_12_67, no labels) | `Mode B vs D (5fb309c, project_pairs_summary_6rows.csv)` | 30 seeds 124815..124844, d=3, W=256, 4096 rounds, labels=0; baseline Mode B (no pair proj) | D=6.951497% vs B=15.472005% (-8.520508 pp [-8.923340, -8.085124]) | **VERIFIED** |
| Held-out pair & single-hot calibration (S20 / G3) | `claims_S1_S24.csv (S20) / r2.jsonl.gz` | 50 held-out seeds, cal seeds 4000-4049, N=256 veto; baseline labels=0 | heldout_alias_single_08: jdp -66.6% [-68.3,-64.6], r2d2 -40.8% [-43.0,-38.6]; held-out pair -12.6% / -10.1% | **VERIFIED** |
| Matched-single regression (alias_single_hot_matched, no labels) | `Mode B vs D (5fb309c, project_pairs_summary_6rows.csv)` | 30 seeds 124815..124844, d=3, W=256, 4096 rounds, labels=0; baseline Mode B | D=9.859212% vs B=3.409017% (6.450195 pp [6.206848, 6.686198]) | **VERIFIED (REG)** |
| PR #29 independent reproduction (30 new seeds, N=256) | `release/AVID_UNIFIED_RC_2026-12-11/RUNS/sachin/ACCEPTANCE_REPORT.md` | 30 new seeds (base 124815), commit 282d616, Verilator 5.020 emulated x86_64; baseline static | alias_single_hot_matched r2d2: veto=8.962%, hybrid_a=7.054%, hybrid_ab=3.340% (static=3.246%); heldout_alias_single_08 r2d2 veto vs jdp +81.6% [+74.6,+88.7] | **VERIFIED (REG)** |
| Task 17 calibrated vs uncalibrated R2D2 archival artifact | `git grep against prior commit a40941f across AVID_EPJ_Patches` | Searched all tracked non-binary files at a40941f for task[ _-]?17 | 0 hits found — no Task 17 file, PR, or table exists in repo | **UNVERIFIED (MISSING ID)** |
| Fresh frozen-M2 calibrated vs uncalibrated avid_r2d2 regression | `HANDOVER_WEEK3/calibrated_r2d2_regression/results.jsonl` | n=10 seeds (124815..124824), d=3, W=256, 4096 rounds, cal_seed=100000000+seed, cpp_cycle_exact_reference_fallback; baseline uncalibrated avid_r2d2 & static | See Table 2 below (paired 5,000x bootstrap 95% CIs) | **VERIFIED** |

## 2. Frozen-M2 Calibrated vs Uncalibrated `avid_r2d2` Regression (Paired 5,000x Bootstrap 95% CIs)

Parameters: `d=3`, `rounds=4096`, `window=256`, `commit_delay=0`, `seeds=124815..124824` (`n=10`), `cal_seed=100000000+seed`.

| Scenario | Mode | Mean LER (%) | Uncal R2D2 (%) | Static (%) | Cal − Uncal R2D2 (pp, 95% CI) | vs Static (pp, 95% CI) | vs `joint_dp_proj` (pp, 95% CI) |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `correlated_noise` | `avid_r2d2` | 4.333 | 4.333 | 8.691 | +0.000 [+0.000, +0.000] | -4.358 [-4.719, -3.997] | +0.002 [-0.088, +0.098] |
| `correlated_noise` | `avid_r2d2+veto256` | 4.331 | 4.333 | 8.691 | -0.002 [-0.007, +0.000] | -4.360 [-4.722, -3.999] | -0.000 [-0.090, +0.098] |
| `correlated_noise` | `avid_r2d2+hybrid_a256` | 4.426 | 4.333 | 8.691 | +0.093 [-0.156, +0.405] | -4.265 [-4.656, -3.898] | +0.095 [-0.112, +0.373] |
| `correlated_noise` | `avid_r2d2+hybrid_ab256` | 4.426 | 4.333 | 8.691 | +0.093 [-0.156, +0.405] | -4.265 [-4.656, -3.898] | +0.081 [-0.139, +0.395] |
| `heldout_multi_pair_12_67` | `avid_r2d2` | 6.621 | 6.621 | 15.437 | +0.000 [+0.000, +0.000] | -8.816 [-9.353, -8.228] | -0.290 [-0.640, +0.034] |
| `heldout_multi_pair_12_67` | `avid_r2d2+veto256` | 6.130 | 6.621 | 15.437 | -0.491 [-0.808, -0.225] | -9.307 [-9.771, -8.740] | -0.781 [-1.357, -0.300] |
| `heldout_multi_pair_12_67` | `avid_r2d2+hybrid_a256` | 5.737 | 6.621 | 15.437 | -0.884 [-1.465, -0.310] | -9.700 [-10.066, -9.358] | -1.174 [-1.704, -0.686] |
| `heldout_multi_pair_12_67` | `avid_r2d2+hybrid_ab256` | 5.535 | 6.621 | 15.437 | -1.086 [-1.657, -0.464] | -9.902 [-10.266, -9.558] | -0.251 [-0.434, +0.005] |
| `alias_single_hot_matched` | `avid_r2d2` | 10.020 | 10.020 | 3.035 | +0.000 [+0.000, +0.000] | +6.985 [+6.567, +7.334] | +0.351 [+0.164, +0.518] |
| `alias_single_hot_matched` | `avid_r2d2+veto256` | 8.875 | 10.020 | 3.035 | -1.145 [-1.458, -0.828] | +5.840 [+5.198, +6.431] | -0.793 [-1.157, -0.447] |
| `alias_single_hot_matched` | `avid_r2d2+hybrid_a256` | 7.038 | 10.020 | 3.035 | -2.981 [-4.327, -1.792] | +4.003 [+2.724, +5.153] | -2.630 [-4.036, -1.363] |
| `alias_single_hot_matched` | `avid_r2d2+hybrid_ab256` | 3.108 | 10.020 | 3.035 | -6.912 [-7.265, -6.514] | +0.073 [+0.005, +0.178] | +0.051 [-0.020, +0.159] |
| `heldout_alias_single_08` | `avid_r2d2` | 15.452 | 15.452 | 4.319 | +0.000 [+0.000, +0.000] | +11.133 [+10.513, +11.656] | +0.325 [-0.151, +0.754] |
| `heldout_alias_single_08` | `avid_r2d2+veto256` | 9.612 | 15.452 | 4.319 | -5.840 [-6.438, -5.339] | +5.293 [+4.656, +5.896] | -5.515 [-6.150, -4.926] |
| `heldout_alias_single_08` | `avid_r2d2+hybrid_a256` | 7.058 | 15.452 | 4.319 | -8.394 [-9.922, -6.875] | +2.740 [+1.240, +4.224] | -8.069 [-9.507, -6.592] |
| `heldout_alias_single_08` | `avid_r2d2+hybrid_ab256` | 4.463 | 15.452 | 4.319 | -10.989 [-11.653, -10.081] | +0.144 [+0.000, +0.432] | +0.032 [+0.000, +0.095] |

## 3. Reconciled Conclusions (Strict Evidence Boundary)
- **Held-out pair gain holds** under both uncalibrated pair projection (`-8.521 pp` on `heldout_multi_pair_12_67` vs Mode B) and calibrated `hybrid_ab` (`N=256`).
- **Matched-single regression is real without `hybrid_ab`**: uncalibrated `joint_dp_proj` / `avid_r2d2` more than triple single-hot LER (`+6.450 pp` / `+10.498 pp` vs Mode B). Default `veto` leaves substantial residual harm under `avid_r2d2` (consistent with PR #29: `8.962%` / `9.442%` vs static `3.246%` / `4.494%`).
- **`hybrid_ab` (Rule A 32-state fit + Rule B Wilson veto) removes most single-hot regression** on `avid_r2d2` while keeping pair gains intact, though minor residual excess over `static` should still be reported explicitly.
- **Policy vs estimator (`joint_dp_proj`)**: Do not claim uncalibrated `avid_r2d2` beats `joint_dp_proj`; report paired CIs directly. *(Note: in Table 2, `avid_r2d2+hybrid_ab256` is paired against `joint_dp_proj+hybrid_ab256`; the other three rows are paired against uncalibrated `joint_dp_proj`, as recorded in `jdp_baseline` in the CSV/JSON.)*
