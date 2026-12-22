# Frozen M2 Principal Matched Decoder Comparison

- **Git HEAD:** `a40941fde96eedadd2524625e9d9f4690bbe33eb` (branch `AVID_EPJ_Patches`)
- **Original RC Tag:** `AVID_UNIFIED_RC_2026-12-18` (`23e2734572579b4405a51c9725fd0d6c34dede72`)
- **Simulator Mode:** `cpp_cycle_exact_reference_fallback` (`emulator/bridge/build/avid_cosim_bridge`)
- **Protocol:** `d=3`, `rounds=4096`, `window=256`, `commit_delay=0`, `seeds=124815..124824` (`n=10` per cell, `cal_seed=100000000+seed`)
- **Total Runs:** `280` in `777.94s` (`workers=3`)
- **Boundary:** Simulation only (no physical FPGA or live QPU hardware execution).

| Scenario | Mode | n | Mean LER (%) | Static (%) | Δ vs Static (pp, 95% CI) | Δ vs `joint_dp_proj` (pp, 95% CI) | Starved |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| `correlated_noise` | `static` | 10 | 8.691 | 8.691 | +0.000 [+0.000, +0.000] | +4.360 [+4.014, +4.702] | 0 |
| `correlated_noise` | `joint_dp_proj` | 10 | 4.331 | 8.691 | -4.360 [-4.702, -4.014] | +0.000 [+0.000, +0.000] | 0 |
| `correlated_noise` | `joint_dp_proj+hybrid_ab256` | 10 | 4.346 | 8.691 | -4.346 [-4.687, -3.999] | +0.015 [-0.073, +0.117] | 0 |
| `correlated_noise` | `avid_r2d2` | 10 | 4.333 | 8.691 | -4.358 [-4.719, -3.997] | +0.002 [-0.088, +0.098] | 0 |
| `correlated_noise` | `avid_r2d2+veto256` | 10 | 4.331 | 8.691 | -4.360 [-4.722, -3.999] | -0.000 [-0.090, +0.098] | 0 |
| `correlated_noise` | `avid_r2d2+hybrid_a256` | 10 | 4.426 | 8.691 | -4.265 [-4.656, -3.898] | +0.095 [-0.112, +0.373] | 0 |
| `correlated_noise` | `avid_r2d2+hybrid_ab256` | 10 | 4.426 | 8.691 | -4.265 [-4.656, -3.898] | +0.095 [-0.112, +0.373] | 0 |
| `heldout_multi_pair_12_67` | `static` | 10 | 15.437 | 15.437 | +0.000 [+0.000, +0.000] | +8.526 [+7.849, +9.146] | 0 |
| `heldout_multi_pair_12_67` | `joint_dp_proj` | 10 | 6.912 | 15.437 | -8.526 [-9.146, -7.849] | +0.000 [+0.000, +0.000] | 0 |
| `heldout_multi_pair_12_67` | `joint_dp_proj+hybrid_ab256` | 10 | 5.786 | 15.437 | -9.651 [-9.954, -9.353] | -1.125 [-1.611, -0.693] | 0 |
| `heldout_multi_pair_12_67` | `avid_r2d2` | 10 | 6.621 | 15.437 | -8.816 [-9.353, -8.228] | -0.290 [-0.640, +0.034] | 0 |
| `heldout_multi_pair_12_67` | `avid_r2d2+veto256` | 10 | 6.130 | 15.437 | -9.307 [-9.771, -8.740] | -0.781 [-1.357, -0.300] | 0 |
| `heldout_multi_pair_12_67` | `avid_r2d2+hybrid_a256` | 10 | 5.737 | 15.437 | -9.700 [-10.066, -9.358] | -1.174 [-1.704, -0.686] | 0 |
| `heldout_multi_pair_12_67` | `avid_r2d2+hybrid_ab256` | 10 | 5.535 | 15.437 | -9.902 [-10.266, -9.558] | -1.377 [-1.938, -0.838] | 0 |
| `alias_single_hot_matched` | `static` | 10 | 3.035 | 3.035 | +0.000 [+0.000, +0.000] | -6.633 [-6.968, -6.284] | 0 |
| `alias_single_hot_matched` | `joint_dp_proj` | 10 | 9.668 | 3.035 | +6.633 [+6.284, +6.968] | +0.000 [+0.000, +0.000] | 0 |
| `alias_single_hot_matched` | `joint_dp_proj+hybrid_ab256` | 10 | 3.057 | 3.035 | +0.022 [+0.000, +0.061] | -6.611 [-6.955, -6.257] | 0 |
| `alias_single_hot_matched` | `avid_r2d2` | 10 | 10.020 | 3.035 | +6.985 [+6.567, +7.334] | +0.351 [+0.164, +0.518] | 0 |
| `alias_single_hot_matched` | `avid_r2d2+veto256` | 10 | 8.875 | 3.035 | +5.840 [+5.198, +6.431] | -0.793 [-1.157, -0.447] | 0 |
| `alias_single_hot_matched` | `avid_r2d2+hybrid_a256` | 10 | 7.038 | 3.035 | +4.003 [+2.724, +5.153] | -2.630 [-4.036, -1.363] | 0 |
| `alias_single_hot_matched` | `avid_r2d2+hybrid_ab256` | 10 | 3.108 | 3.035 | +0.073 [+0.005, +0.178] | -6.560 [-6.904, -6.223] | 0 |
| `heldout_alias_single_08` | `static` | 10 | 4.319 | 4.319 | +0.000 [+0.000, +0.000] | -10.808 [-11.145, -10.388] | 0 |
| `heldout_alias_single_08` | `joint_dp_proj` | 10 | 15.127 | 4.319 | +10.808 [+10.388, +11.145] | +0.000 [+0.000, +0.000] | 0 |
| `heldout_alias_single_08` | `joint_dp_proj+hybrid_ab256` | 10 | 4.431 | 4.319 | +0.112 [+0.000, +0.337] | -10.696 [-11.140, -10.161] | 0 |
| `heldout_alias_single_08` | `avid_r2d2` | 10 | 15.452 | 4.319 | +11.133 [+10.513, +11.656] | +0.325 [-0.151, +0.754] | 0 |
| `heldout_alias_single_08` | `avid_r2d2+veto256` | 10 | 9.612 | 4.319 | +5.293 [+4.656, +5.896] | -5.515 [-6.150, -4.926] | 0 |
| `heldout_alias_single_08` | `avid_r2d2+hybrid_a256` | 10 | 7.058 | 4.319 | +2.740 [+1.240, +4.224] | -8.069 [-9.507, -6.592] | 0 |
| `heldout_alias_single_08` | `avid_r2d2+hybrid_ab256` | 10 | 4.463 | 4.319 | +0.144 [+0.000, +0.432] | -10.664 [-11.140, -10.081] | 0 |
