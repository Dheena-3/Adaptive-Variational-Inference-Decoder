# R8: where the stock scheduler stops committing (fine delay scan with complete bursts, post-hoc)

Scenario burst_len, burst starting at round 2048 with the full burst inside the horizon (horizons 6204 / 11144 / 26144 rounds for bursts of 60 / 5000 / 20000 rounds, as in R3), joint_dp_proj, stock scheduler, seeds 2026-2028, 171 runs, none failed. 1 round = 1 us assumed. This replaces R7, whose horizon of 6204 rounds cut the 5000-round burst to 4156 rounds.

| burst | window W | delay D | weight-bank commits (min-max, 3 seeds) | adaptive == static |
|---|---|---|---|---|
| 60 | 256 | 256 | 20-22 | 0/3 |
| 60 | 256 | 257 | 3-4 | 1/3 |
| 60 | 256 | 300 | 3-4 | 1/3 |
| 60 | 256 | 512 | 3-3 | 1/3 |
| 60 | 256 | 513 | 1-1 | 3/3 |
| 60 | 256 | 600 | 1-1 | 3/3 |
| 60 | 256 | 768 | 1-1 | 3/3 |
| 60 | 256 | 769 | 1-1 | 3/3 |
| 60 | 256 | 1024 | 1-1 | 3/3 |
| 60 | 512 | 512 | 12-12 | 2/3 |
| 60 | 512 | 513 | 1-1 | 3/3 |
| 60 | 512 | 600 | 1-1 | 3/3 |
| 60 | 512 | 1024 | 1-1 | 3/3 |
| 60 | 512 | 1025 | 1-1 | 3/3 |
| 60 | 512 | 1536 | 1-1 | 3/3 |
| 60 | 1024 | 1024 | 6-6 | 2/3 |
| 60 | 1024 | 1025 | 1-1 | 3/3 |
| 60 | 1024 | 1100 | 1-1 | 3/3 |
| 60 | 1024 | 2048 | 1-1 | 3/3 |
| 5000 | 256 | 256 | 35-41 | 0/3 |
| 5000 | 256 | 257 | 3-6 | 0/3 |
| 5000 | 256 | 300 | 3-6 | 0/3 |
| 5000 | 256 | 512 | 3-6 | 0/3 |
| 5000 | 256 | 513 | 1-3 | 3/3 |
| 5000 | 256 | 600 | 1-3 | 3/3 |
| 5000 | 256 | 768 | 1-3 | 3/3 |
| 5000 | 256 | 769 | 1-1 | 3/3 |
| 5000 | 256 | 1024 | 1-1 | 3/3 |
| 5000 | 512 | 512 | 20-21 | 0/3 |
| 5000 | 512 | 513 | 1-2 | 2/3 |
| 5000 | 512 | 600 | 1-2 | 2/3 |
| 5000 | 512 | 1024 | 1-2 | 2/3 |
| 5000 | 512 | 1025 | 1-1 | 3/3 |
| 5000 | 512 | 1536 | 1-1 | 3/3 |
| 5000 | 1024 | 1024 | 10-10 | 0/3 |
| 5000 | 1024 | 1025 | 1-1 | 3/3 |
| 5000 | 1024 | 1100 | 1-1 | 3/3 |
| 5000 | 1024 | 2048 | 1-1 | 3/3 |
| 20000 | 256 | 256 | 89-94 | 0/3 |
| 20000 | 256 | 257 | 9-13 | 0/3 |
| 20000 | 256 | 300 | 9-13 | 0/3 |
| 20000 | 256 | 512 | 9-13 | 0/3 |
| 20000 | 256 | 513 | 1-2 | 2/3 |
| 20000 | 256 | 600 | 1-2 | 2/3 |
| 20000 | 256 | 768 | 1-2 | 2/3 |
| 20000 | 256 | 769 | 1-1 | 3/3 |
| 20000 | 256 | 1024 | 1-1 | 3/3 |
| 20000 | 512 | 512 | 50-51 | 0/3 |
| 20000 | 512 | 513 | 1-2 | 2/3 |
| 20000 | 512 | 600 | 1-2 | 2/3 |
| 20000 | 512 | 1024 | 1-2 | 2/3 |
| 20000 | 512 | 1025 | 1-1 | 3/3 |
| 20000 | 512 | 1536 | 1-1 | 3/3 |
| 20000 | 1024 | 1024 | 25-25 | 0/3 |
| 20000 | 1024 | 1025 | 1-1 | 3/3 |
| 20000 | 1024 | 1100 | 1-1 | 3/3 |
| 20000 | 1024 | 2048 | 1-1 | 3/3 |

Reading:
- D <= W: commits are normal in every run.
- D > W: commits collapse (for example 1-6 instead of 35-41 at W=256 with the 5000-round burst) and adaptive is almost always equal to static, but not always: a pending commit can survive when the epochs after it request no new schedule (HOLD_LAST_GOOD in fallback_fsm.cpp). A trace at W=256, D=600 shows two hold epochs (17 and 28).
- Boot-only (1 commit, adaptive == static in all 3 seeds) from: W=256: D=513 with the 60-round burst, D=769 (3W+1) with 5000 and 20000 rounds; W=512: D=513 with 60 rounds, D=1025 (2W+1) with the longer bursts; W=1024: D=1025 (W+1) in all three.
- The fallback FSM allows at most two consecutive holds before it forces a static commit, which is consistent with no commit landing beyond about 3W in any run (code reading, not proven). The edge is therefore an observation from the tested scenarios, not a fixed limit of causal_scheduler.cpp.
