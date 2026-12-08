**SUPERSEDED by r8_delay_edge.md.** R7 used a horizon of 6204 rounds, so the configured 5000-round burst was cut to 4156 rounds (burst_window_rounds = 4156), and the '512-round floor' it reported is an artifact of that scenario. Kept for the record.

# R7: where the stock scheduler stops committing (fine delay scan, post-hoc)

Scenario burst_len (burst 5000 rounds from round 2048), joint_dp_proj, seeds 2026-2030, 6204 rounds, stock scheduler, 150 runs, none failed. 1 round = 1 us assumed.

| window W | delay D | weight-bank commits (min-max, 5 seeds) | adaptive == static | state |
|---|---|---|---|---|
| 256 | 240 | 19-23 | 0/5 | normal |
| 256 | 255 | 19-23 | 0/5 | normal |
| 256 | 256 | 19-23 | 0/5 | normal |
| 256 | 257 | 2-4 | 1/5 | degraded |
| 256 | 258 | 2-4 | 1/5 | degraded |
| 256 | 260 | 2-4 | 1/5 | degraded |
| 256 | 288 | 2-4 | 1/5 | degraded |
| 256 | 300 | 2-4 | 1/5 | degraded |
| 256 | 384 | 2-4 | 1/5 | degraded |
| 256 | 511 | 2-4 | 1/5 | degraded |
| 256 | 512 | 2-4 | 1/5 | degraded |
| 256 | 513 | 1-1 | 5/5 | never commits (boot only) |
| 256 | 768 | 1-1 | 5/5 | never commits (boot only) |
| 256 | 1024 | 1-1 | 5/5 | never commits (boot only) |
| 512 | 500 | 12-12 | 0/5 | normal |
| 512 | 511 | 12-12 | 0/5 | normal |
| 512 | 512 | 12-12 | 0/5 | normal |
| 512 | 513 | 1-1 | 5/5 | never commits (boot only) |
| 512 | 514 | 1-1 | 5/5 | never commits (boot only) |
| 512 | 520 | 1-1 | 5/5 | never commits (boot only) |
| 512 | 600 | 1-1 | 5/5 | never commits (boot only) |
| 512 | 1024 | 1-1 | 5/5 | never commits (boot only) |
| 1024 | 1000 | 6-6 | 0/5 | normal |
| 1024 | 1023 | 6-6 | 0/5 | normal |
| 1024 | 1024 | 6-6 | 0/5 | normal |
| 1024 | 1025 | 1-1 | 5/5 | never commits (boot only) |
| 1024 | 1026 | 1-1 | 5/5 | never commits (boot only) |
| 1024 | 1100 | 1-1 | 5/5 | never commits (boot only) |
| 1024 | 1500 | 1-1 | 5/5 | never commits (boot only) |
| 1024 | 2048 | 1-1 | 5/5 | never commits (boot only) |

Reading: commits are normal for D <= W. They stop completely (only the boot commit) for D > max(W, 512): the edge is D = 513 at W = 256 and 512, and D = 1025 at W = 1024. At W = 256 the zone 257 <= D <= 512 is degraded (2-4 commits instead of about 21). The cause of the 512 floor was not identified.
