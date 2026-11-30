Repo: Teraformer09/Adaptive-Variational-Inference-Decoder, commit 54da68d92778e4e1ffde9514aaaae585638761ff (origin/AVID_EPJ_Patches)

1) One-round test case (trajectory test_traj_00_s30000, round 208):
   Run from the root of this checkout:
   git worktree add ../avid-54da68d 54da68d
   python3 -I verification/sachin/testcase/one_round_case.py ../avid-54da68d 208
   Full-trajectory scoring: see verification/sachin/testcase/trajectory_scoring.log (CausalStreamRunner, window 512, commit delay 20, K=3; the log header records these settings, but the script that produced the log is not included)

2) Stim/PyMatching demo (scripts are in verification/sachin/stim_demo):
   pip install stim pymatching numpy scipy pandas matplotlib
   cd verification/sachin/stim_demo && python3 check_dhaya.py && python3 check_stim.py && python3 check_decoders.py && python3 run_b.py && python3 run_trap.py && python3 make_figs.py
   Hot pair = scenario R1 (q4=0.055, pair 4-5=0.075), R2 burst level. Hot single = R3 (q4=0.055, q3=0.075), R4.
   Seeds: Stim sampler 1000+scenario index, 40 estimation seeds, trap curve seeds 77 / 5 / 99.
   Daemon scenarios: correlated_noise vs alias_single_hot (daemon_scenario_patch.diff), seeds 2026-2035, window 256, 4096 rounds.
   The alias swaps are not histogram-matched: this applies to Stim R3 vs R1, R4 vs R2, and daemon alias_single_hot vs correlated_noise. For R1 vs R3 and for the daemon pair, the probability of an odd number of faults among the 0x4 mechanisms is 9.84% (pair hot) vs 9.18% (single hot).
