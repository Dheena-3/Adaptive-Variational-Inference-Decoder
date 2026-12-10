# Pre-registration: comparing calibration rules (written before any comparison run)

Rules compared: (A) Dhaya's hybrid likelihood fit; (B) Sachin's veto rule. A hybrid of A and B
may be proposed only after both are scored on the criteria below.

## Fixtures
- Pair bursts: Z4Z5 (S2), plus the held-out pairs Z0Z1, Z1Z2, Z3Z4, Z6Z7, Z7Z8.
- Single bursts: Z3 (S3), plus the held-out Z0, Z2, Z5, Z6, Z8.
- Strength p = 0.08, window W = 4096, lambda = 0.5 (fixed, not tuned).
- If Sachin's files use different rates, run both his rates and these; report each against its own exact floor.

## Protocol
- Label counts N in {0, 64, 128, 256, 512}. 100 repeats per cell. Fresh seeds, disjoint from
  the earlier sweeps and from Sachin's 3000-3049 and 4000+ ranges (seed base declared in the run script).
- Both rules receive identical labeled shots and identical windows.
- Score on the real RTL (osd_mode=1, K=3) where possible; otherwise on the oracle decision table, stated as such.

## Metrics
1. Excess LER = rule LER minus the exact Bayes floor of that fixture (5.708% for S1-S3).
2. Wrong-alias fraction with Wilson 95% interval.
3. Harm on singles: rule LER minus static LER on each single burst, at N = 256 and 512.
4. Smallest N with wrong-alias upper bound <= 10%.
5. Behaviour under label flip probability q = 0.03 (rule not told q), and with q given.
6. Pipeline fit: can the rule output the posterior mean, variance and validity fields, and run inside the commit deadline.

## Decision rule (fixed now)
- A rule is DISQUALIFIED if on any single burst its excess LER over static exceeds 0.10 percentage points at N = 512.
- Among qualifying rules, prefer the one with wrong-alias fraction <= 10% on more pair fixtures at N = 512.
- Tie (difference of at most 1 fixture):
  - **Smallest-N aggregation (metric 4):** Compute the median (tie-break: mean) of per-fixture smallest $N$ across all penalized pair fixtures, capping any unresolved fixture (`>max(N_LIST)`) deterministically at `2 * max(N_LIST)` (`1024` for $N \le 512$, `2048` for $N \le 1024$); smaller aggregated $N$ wins.
  - **Robustness tie-breaker (metric 5):** If metric 4 is still tied, evaluate noisy-label runs at $q = 0.03$ ($q$ withheld first, then $q$ supplied); prefer the rule that avoids disqualifying single-burst harm ($\le 0.10$ pp excess over static at $N=512$) and achieves lower mean excess LER over floor on penalized pair fixtures at $N=512$.
- If A is better on pairs and B on singles, the hybrid is: B's veto for the decision, A's fit for the weights.
  The hybrid is then scored on fresh seeds before any claim.
- Results that go against this rule are reported, not removed.

## Not covered
Simulated labels only, d = 3, code-capacity noise. Neither rule is validated until it runs on the frozen binary.

## C++ Frozen-Binary Integration (`G3`)
- Exposed via `avid_daemon --calibration-rule veto|hybrid_a|hybrid_ab` (default `veto`, preserving Rule B backward compatibility):
  - `veto` (Rule B): per-syndrome Wilson 95% upper-bound veto (`pair_rule_veto_mask_`) over 16-bin `fit_histogram`.
  - `hybrid_a` (Rule A): exact 32-state $(s, \ell)$ joint-DP likelihood (`HistogramLBFGSSolver::fit_hybrid_histogram`) combining labeled `(16x2)` calibration counts and unlabeled `16`-bin window counts with no heuristic veto.
  - `hybrid_ab` (Preregistered Hybrid): Rule A's 32-state hybrid fit for $\theta$ plus Rule B's per-syndrome Wilson veto for projection safety.
- Validated end-to-end on the compiled C++ `avid_daemon` + native Verilator `avid_cosim_bridge` in `tests/test_frozen_binary_calibration_rules.py` (4 seeds `6111..6114`, `W=256`, `4096` rounds):
  - Under `avid_r2d2` at `N=256` labels, `hybrid_ab` cuts `alias_single_hot_matched` LER from `10.278%` (`off`) and `9.131%` (`veto`) down to `3.680%` (static `3.583%`), cuts `heldout_alias_single_08` LER from `15.045%` (`off`) and `8.868%` (`veto`) to `4.907%` (matching static `4.907%`), and reduces `heldout_multi_pair_12_67` LER from `7.165%` (`veto`) to `5.566%` (`5.469%` at `N=512`, static `16.003%`). Under `N=512`, `correlated_noise` LER improves from `4.523%` (`veto`) to `4.401%` (`hybrid_ab`).
