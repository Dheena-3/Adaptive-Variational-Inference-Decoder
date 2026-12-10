# Re-check on the latest upstream head (8 Dec 2026)

Upstream `AVID_EPJ_Patches` at 7899c4e (37 commits after 3e75ef7, including my merged PR 15 and the coset-oracle PR 17). Built the daemon and the C++ fallback bridge unchanged in a scratch worktree and replayed the stored job lists: R1 (3150), R2 subset L0/L256/L1024/unlabeled (2400), R3 (900), R7 delay scan (150). 6,600 runs, none failed.

Result: failure counts (AVID and static) and weight-bank commit counts are identical to the 3e75ef7 runs in 6,600 of 6,600 runs (`compare_head.py`).

What changed upstream in decoder-side code after my merge: only `avid_daemon.cpp` (41 lines, commit 769b891): epoch/commit bookkeeping (a commit counts only if the hardware epoch advances by one, request ids and commit cycles in the trace, a reconciliation check). No change to `causal_scheduler.cpp`, the estimator, the projection, the checkpoints or the RTL.

Consequences:
- All findings that depend on decoding hold unchanged (matched-single trap, G3, label budget, replay).
- The stock-scheduler defect is still present: delay 1500 at window 256 gives 1 commit (boot only) and 0 adaptive commits, delay 256 gives 23 and 22.
- The new reconciliation flag does not catch it: `epoch_commit_reconciled` is true in the dead case, because no commit is ever requested, so requests equal acknowledgements (0 = 0). A health check should compare epochs scheduled with commits landed.
- Not rerun: label-noise (R5) and the seeds 3050-3099 block (R6) need `--calibration-label-flip`, which is only on PR 20; native Verilator was not rebuilt at this head.
