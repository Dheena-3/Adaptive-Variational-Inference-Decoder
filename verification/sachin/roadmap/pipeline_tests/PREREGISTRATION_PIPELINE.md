# Pipeline tests: pre-registration (9 Dec 2026)

Purpose. The independent challenger writes the tests and their pass rules; the pipeline owner makes the full stack able to run them. This file fixes the rules **before** any evaluation run, in the same way as the earlier roadmap pre-registration.

## Protocol
1. The tests, rules and thresholds below are committed (the commit that adds this file is the registration).
2. The pipeline owner freezes a pipeline commit and tells the challenger its hash.
3. The challenger then reveals the evaluation seed block. It was drawn at random and sealed now: `sha256("<seed_base>:<salt>")` = `ad1ee87b32897b2bd7308f8907f85db1fe8fd3f7069141a0990cbbc4a94428e4`. The block has 100 consecutive seeds starting at `seed_base` (8100 to 8800 in steps of 100). The pipeline owner can verify the reveal against this hash.
4. The pipeline owner runs `python tN.py jobs --seed-base <seed_base> --n-seeds <n>` for each test and produces `results.jsonl` in the schema of `common.py` with `pipeline_commit` equal to the frozen commit. Stimulus files for T4 come from `stimulus.py`/`t4 jobs`.
5. The challenger runs `python tN.py check --results results.jsonl` and reports the verdict unedited. A rerun needs a new seed block; the thresholds do not change after seeing results.
6. Public dry-run seeds 7000 to 7029 are for debugging the pipeline and are never used for evaluation. Seeds 6000 and up outside 8100 to 8899 belong to other users and are not used here.

Verdicts: PASS, FAIL, INCONCLUSIVE (a needed field or comparison is missing). Exit codes 0, 1, 2.

## The five tests
| Test | What the pipeline must do | Pass rule (all checks) |
|---|---|---|
| T1 matched alias trap | run correlated_noise and alias_single_hot_matched with modes static, joint_dp_proj, avid_r2d2, 30 seeds, 4096 rounds, window 256 | exact model: the two scenarios share the 16-bin histogram (max difference < 1e-9); scoring against the true error; static LER within 4 SE of the exact value; pair scenario: change vs static, 95% interval upper bound < -30%; single scenario: lower bound > +100% (the pipeline must reproduce the independent model's prediction) |
| T2 commit delay vs window | burst_len (5000-round burst, 11144 rounds), joint_dp_proj, windows 256 and 1024, delays 0, W, W+1, 2W, 3W+1, 1500, 5000, 5 seeds per cell | D <= W: commits >= 0.5 x epochs. `--expect stock` (documents the current defect): D >= 3W+1 gives only the boot commit and adaptive equals static in every seed. `--expect fixed` (acceptance of a repaired scheduler): every cell has commits >= (the same run set's zero-delay minimum) - ceil(D/W) - 1, and adaptive differs from static |
| T3 label veto on held-out aliases | heldout_alias_single_08 and heldout_multi_pair_12_67, modes joint_dp_proj and avid_r2d2, labels 0 and 256, 50 seeds; calibration seeds 20000 + seed | scoring against the true error; calibration seeds recorded and disjoint from evaluation seeds; static LER within 4 SE of exact; paired change of labels 256 vs 0 (98.75% interval, Bonferroni over four comparisons): singles upper bound < 0, pairs upper bound < +2% |
| T4 truth scoring in replay | replay correlated_noise files of kinds sidecar, zeros, seqno (static and joint_dp_proj, 30 seeds) and report scoring_source and the file hash | sidecar runs are scored against the sidecar (scoring_source sidecar) and static LER is within 4 SE of exact; zeros and seqno runs must be refused (scoring_source none), not reported as results |
| T5 commit invariants and RTL | burst_len, joint_dp_proj, window 256, delays 0, 256, 600, 1500, 5 seeds, with the per-epoch trace, on the RTL and on a reference backend | hw_epoch never decreases and rises by at most 1 per epoch; a checksum change between epochs must come with an hw_epoch advance; final hw_epoch equals weight_bank_commits except for commits landing after the last trace entry (at most ceil(tail/W)); a run that schedules at least ceil(D/W)+3 epochs and never commits after boot must raise health_flag; RTL and reference give identical failure counts on every paired run; K=3 core cycles equal 17 |

Statistics: paired by seed, percentile bootstrap, 5000 resamples, fixed seed 0 inside the checker.

## Known expected outcomes on the current stack (public dry-run seeds)
See `BASELINE_current_stack.md`: T1 PASS, T2 PASS with `--expect stock` and FAIL with `--expect fixed`, T3 PASS, T4 FAIL (replay cannot score against the true error), T5 FAIL only on the silent-failure check. These baselines were measured on the daemon-internal generator, which is itself one of the things T4 and T5 question.

## Not covered
Hardware timing and the physical timebase (1 round = 1 microsecond is assumed); distance 5; correlated readout errors; a calibration regime different from the evaluated one; the quality of the pipeline's own stimulus generator beyond the exact-model checks.

## Revision log
- 9 Dec 2026, before any evaluation run and before the seed block was revealed: the T2 `--expect fixed` bound was changed from `epochs - ceil(D/W) - 2` to `(zero-delay minimum) - ceil(D/W) - 1`. A first measurement of the repaired scheduler (FIFO option on our daemon, dry-run seeds) showed that even at zero delay some epochs are held and commit 39 to 42 of 43 times, so the absolute bound was too strict. The relative bound keeps the intent (no commits lost beyond those in flight).
- 9 Dec 2026, same conditions: T5 invariant I3 now allows commits that land in the tail after the last epoch's trace entry. A repaired scheduler showed that with delays such as 600 a commit can land between the last trace entry and the end of the run, so the trace's final hw_epoch can be one below the final commit count. The unpatched stock scheduler passes both versions on the dry-run seeds.
