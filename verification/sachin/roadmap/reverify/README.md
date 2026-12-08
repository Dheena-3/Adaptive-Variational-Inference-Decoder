# Re-verification of the complete report (5 Dec 2026)

What was rerun and the outcome is in Appendix B of `ieee/complete_report.tex`. This folder holds the pieces that were not already in the repository.

| File | Purpose |
|---|---|
| `harness.cpp` | C++ harness over the unchanged V1 `noise_model.cpp`, `lbfgs_optimizer.cpp`, `lbfgs_solver.cpp` (54da68d). `V t0..t20` prints marginal and pair-projected Q7.8 LLRs; `H h0..h15` fits a histogram with 20/22/300 L-BFGS iterations. |
| `check.py` | 3,000 random vectors (C++ vs Python port) and 160 Stim windows (Table XII). |
| `v1run.py` | V1 daemon batch runner (short socket paths for macOS). |
| `v1_full.json.gz`, `v1_drift.json.gz`, `v1_burst.json.gz` | V1 reruns: 100-run matrix, drift, burst windows. |
| `replay_gen.cpp` | Builds replay packet files with the repository codec `avid_pack_packet_u64`: A sequence numbers, B zeros, C true errors. |

## Commands
Run from a checkout of this branch. `REV` is this folder and `P1` the Phase 1 scripts; every path below is absolute so the working directory does not matter.
```
REPO=$(git rev-parse --show-toplevel); REV=$REPO/verification/sachin/roadmap/reverify; P1=$REPO/verification/sachin/roadmap/phase1
SEEDS=$(seq -s, 2026 2035)        # 2026,2027,...,2035 (v1run.py needs the full list)

# V1 build (scratch worktree at 54da68d with the scenario patch)
git worktree add --detach /tmp/v1 54da68d
git -C /tmp/v1 apply $REPO/verification/sachin/roadmap/phase1/daemon_scenario_patch.diff
cmake -S /tmp/v1/software -B /tmp/v1/build/sw -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/v1/build/sw --target avid_daemon
cmake -S /tmp/v1/emulator/bridge -B /tmp/v1/build/br -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/v1/build/br

# C++ checks (harness over the unchanged V1 sources)
(cd /tmp/v1/software && c++ -O2 -std=c++17 -Isrc -Iinclude -I.. $REV/harness.cpp src/inference/noise_model.cpp src/inference/lbfgs_optimizer.cpp src/estimator/lbfgs_solver.cpp -o /tmp/harness)
python $REV/check.py $P1 /tmp/harness          # needs stim, pymatching, numpy, scipy; exits nonzero on harness failure

# V1 daemon reruns (nonzero exit if any run fails or times out)
export V1_BRIDGE=/tmp/v1/build/br/avid_cosim_bridge V1_DAEMON=/tmp/v1/build/sw/avid_daemon V1_CHECKPOINT=/tmp/v1/checkpoints/r2d2_v1_trained.bin
python $REV/v1run.py correlated_noise,alias_single_hot static,marginal_lbfgs,joint_dp_proj,avid_r2d2,b4_oracle $SEEDS 4096 256 v1_full.json
python $REV/v1run.py slowly_drifting_noise static,joint_dp_proj,avid_r2d2,b4_oracle $SEEDS 4096 256 v1_drift.json
python $REV/v1run.py burst_disturbance,short_burst_60us_vs_10ms static,joint_dp_proj,avid_r2d2 $SEEDS 4096 256,1024 v1_burst.json

# Replay files: errors sampled from correlated_noise (q4 .055, pair45 .075), numpy seed 2026; the fixture is $REV/replay_errz.txt (one integer per line)
c++ -O2 -std=c++17 -I/tmp/v1/software/src $REV/replay_gen.cpp /tmp/v1/software/src/ingress/packet_validator.cpp -o /tmp/gen && /tmp/gen < $REV/replay_errz.txt    # writes A_seq.bin, B_zero.bin, C_truth.bin in the current directory
/tmp/v1/build/sw/avid_daemon --backend sim --socket /tmp/r.s --scenario correlated_noise --controller-mode static --rounds 4096 --window 256 --seed 2026 --stim-bin A_seq.bin --metrics-out a.json   # start the bridge on /tmp/r.s first
```
Results: A 3,970 failures, B 0, C 361 (equal to the independent count).

Phase 1 scripts (now in `../phase1/`) were rerun in a fresh venv (Stim 1.16, PyMatching 2.4); Phase 2 and 3 from stored raw data (`task25_calibration/analyze.py`, `scripts/analyze_roadmap.py`, `scripts/cmp_native.py`).
