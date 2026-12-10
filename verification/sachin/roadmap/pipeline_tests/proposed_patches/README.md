# Proposed patches (from the independent challenge, 9 Dec 2026)

Two small patches, written against upstream `AVID_EPJ_Patches` 7899c4e (both apply cleanly). They are proposals for the implementation owner: the tests in `..` are the judge, and the patches are not part of the validation claims.

| Patch | Problem it fixes | Size |
|---|---|---|
| `0001-commit-health-metric.patch` | `epoch_commit_reconciled` stays true when a scheduler never commits (requests = acks = 0). Adds `commit_scheduled_epochs`, `commit_landed` and `commit_starved` to the metrics (starved = at least ceil(delay/window)+3 epochs scheduled and no adaptive commit ever landed). Additive: no behaviour change | 3 metric fields, about 20 lines in `avid_daemon.cpp` |
| `0002-causal-scheduler-commit-queue.patch` | The scheduler keeps one pending slot and every new schedule pushes its due round forward, so with a delay longer than the window almost no commit lands (finding of the delay scans). Replaces the single slot by a 64-entry queue: each bank lands at its own window_end + delay, the newest due bank wins | about 35 lines in `causal_scheduler.{h,cpp}` |

## Evidence (public dry-run seeds, see `../BASELINE_*.md`)
| Test | Upstream 7899c4e | With the two patches |
|---|---|---|
| T1 matched alias trap | PASS | PASS |
| T2 commit delay (`--expect fixed`) | FAIL (boot-only beyond 3W) | PASS (commits land at every delay, adaptive differs from static) |
| T3 label veto, held-out | PASS | PASS |
| T4 truth scoring in replay | FAIL | FAIL (not addressed by these patches) |
| T5 invariants and RTL | FAIL on I4 (silent failure) | PASS, RTL equals reference on 20 of 20 paired runs |

No regression: at zero delay the patched scheduler gives identical failure and commit counts to the original on 580 of 580 sampled runs (T1 and T3 job lists), and the metric patch changes no decoding result (180 of 180).

## Caveats the owner should weigh
- **Hardware.** A software queue fixes the simulation. If the FPGA weight bank has a single pending slot, a delay longer than the window cannot be implemented that way in hardware, and the design question becomes what the controller should do with a stale bank. The queue patch only shows what the software path can do.
- **Struct layout.** The queue fields are appended to `avid_causal_scheduler_t`, and the header comment says the struct is shared with C11 code for layout parity; the legacy single-slot fields mirror the queue head. Check the C driver before adopting.
- **X weights.** The daemon keeps one pending X-weight bank (`g_pending_q78_x`); only the Z weights are queued. This is irrelevant for the Z-error d=3 model but would need a per-entry copy for a full X/Z design.
- **T4 (replay truth)** needs a true-error sidecar reader and a refusal rule for unscorable files; the file format is in `../stimulus.py`. That change touches the stimulus/replay stack and is left to the owner.
- Choice of depth 64 is arbitrary: delay/window of 20 needs about 20 entries (delay 5000, window 256); overflow drops the oldest and is counted.
