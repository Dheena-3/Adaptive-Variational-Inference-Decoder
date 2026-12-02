# Pre-registration: Sachin's roadmap-closure runs (written 2 Dec 2026, before any of these runs)

Base code: Teraformer09/AVID_EPJ_Patches 3e75ef7, branch sachin-roadmap-closure. Simulation only. The daemon is d=3 only.
Bridge: C++ cycle-exact fallback unless a run is marked "native Verilator".

## Shared rules
- Statistic: relative change in mean LER between two arms, paired by seed. 95% percentile CI from 5000 bootstrap resamples over seeds (numpy default_rng(0)).
- A change counts as real only if its CI excludes 0. Holm correction across the four G3 primary comparisons below.
- Timebase assumption: 1 syndrome round = 1 us. The team has not agreed a timebase; every time figure is labelled with this assumption.
- Failed runs are logged and counted, never dropped silently.
- Seeds: non-held-out scenarios use evaluation seeds 2026-2075; held-out scenarios use 3000-3049; labeled-calibration shots use seeds 4000 + (index of the evaluation seed), which never overlap evaluation seeds.

## Scenarios
Existing: correlated_noise, alias_single_hot, heldout_multi_pair_12_67, heldout_phenomenological_readout, heldout_spatial_3qubit_streak.
Added (analysis only):
- alias_single_hot_matched: Z4 = 0.055, pair(4,5) = 0.004, Z3 = a with (1-2a)(1-2*0.004) = (1-2*0.012)(1-2*0.075). Exactly the same 16-bin syndrome distribution as correlated_noise.
- heldout_alias_single_08: singles as in heldout_multi_pair_12_67 (Z1 = Z2 = 0.042, Z6 = Z7 = 0.045), pairs (1,2) and (6,7) at 0.004, Z0 and Z8 raised so the syndrome distribution equals heldout_multi_pair_12_67 exactly. Never used while designing the label rule.
- burst_len: correlated_noise rates during [burst_start, burst_start + burst_rounds), stationary background outside.

## Labeled calibration rule (Sachin's, fixed before running)
N labeled shots from the device at round 0 (separate RNG). For each shot: syndrome s, static correction c(s), label = whether c(s) leaves a logical error. For each syndrome g where the pair rule can act: k_g failures of the static single fix out of n_g shots. Veto the pair rule at g if the Wilson 95% upper bound of k_g / n_g is below 0.5. No other parameter is tuned.

## Experiments and decision rules
R1 (C2, C5, C7): all nine controller modes on all seven stationary scenarios, 50 seeds each, 4096 rounds, window 256. Descriptive: each mode vs static, paired CI. No pass/fail rule.

R2 (C4, G3): joint_dp_proj and avid_r2d2, label budgets 0/64/128/256/512/1024 plus unlabeled calibration at 256 shots.
G3 primary comparisons (labeled 256 vs labels off, same mode):
1. heldout_alias_single_08, joint_dp_proj
2. heldout_alias_single_08, avid_r2d2
3. heldout_multi_pair_12_67, joint_dp_proj
4. heldout_multi_pair_12_67, avid_r2d2
G3 passes if 1 and 2 show a reduction (Holm-adjusted CI upper bound < 0) AND 3 and 4 show no harm beyond +2% (CI upper bound < +2%). Otherwise the calibration claim is restricted to what the data show.

R3 (C3): burst lengths 60/600/5000/20000/50000 rounds, commit delay 0/256/1500/5000 rounds, window 256 and 1024; static, joint_dp_proj, avid_r2d2; seeds 2026-2035. Descriptive: burst-window LER vs static, and recovery epochs. A burst is "usefully tracked" if burst-window LER is below static with CI excluding 0.

R4: exact Bayes-optimal LER for each stationary scenario from the true parameters (exact 16 x 2 joint distribution). Reference floor, no test.

Native Verilator check: rerun a subset natively; per-run failure counts are expected to equal the fallback's. Any difference is reported.
