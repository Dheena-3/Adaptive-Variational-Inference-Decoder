# AVID V2 Release Freeze Memo — `AVID_UNIFIED_RC_2026-12-11`

## 1. Executive Decision

`AVID_UNIFIED_RC_2026-12-11` is approved as the unified release candidate on branch `AVID_EPJ_Patches` integrating:
- Full 5-layer V2 runtime architecture (Layer 1 canonical `0xAAEC0001` packets + `.truth.u16` sidecar, Layer 2 82-D R2D2 V2 C++17 runtime `4ac023567ee12819...`, Layer 3 Bayesian estimator + hybrid calibration + 64-entry causal queue, Layer 4 AF_UNIX RPC co-sim bridge + ARM/ARM64 QEMU guests, Layer 5 250 MHz Verilator RTL).
- All 6 December 5–11 integration & freeze checklist closures (`G2`, `G3`, `G4`, `G5`, and `Section F`).

## 2. Gate G1–G7 Closure Matrix

| Gate | Requirement | Resolution & Evidence | Status |
|---|---|---|---|
| G1 | Zero ground-truth leakage on decoding path | `avid_daemon` decodes purely from syndrome ring buffer; `b4_oracle` isolated and named; `LEAKAGE_AUDIT.md` & `strip_truth_for_decoder` enforced | PASS |
| G2 | Sidecar truth scoring, fail-closed replay, byte-identical Layer-1 4-mode replay | `avid_daemon --truth-bin` reads `.truth.u16`; unscorable streams report `scoring_source="none"`; `T4` PASS (`n=122,880`); `canonical_stream.py` & `--layer1-stim` share byte-identical `.bin` + `.truth.u16` (`tests/test_layer1_matched_four_mode_replay.py`, `tests/test_sidecar_truth_scoring.py`) | PASS |
| G3 | Calibration Rule A/B integration on frozen C++ binary | `NoiseModel` 32-state `(s, l)` joint-DP + `HistogramLBFGSSolver::fit_hybrid_histogram` wired as `--calibration-rule veto|hybrid_a|hybrid_ab` (default `veto`); `hybrid_ab` cuts single-alias `avid_r2d2` LER (`10.278% -> 3.680%`, `15.045% -> 4.907%`) while improving `heldout_multi_pair_12_67` (`7.165% -> 5.566%`) in `tests/test_frozen_binary_calibration_rules.py` and `T3` PASS | PASS |
| G4 | Causal commit queue (`D > W` non-starving commits) | 64-entry circular commit queue promoted into `software/src/control/causal_scheduler.{h,cpp}`; `test_causal_scheduler_commit_queue` PASS; Sachin `T2 --expect fixed` PASS across all 14 `(W, D)` cells; `T5` PASS on Verilator RTL (`I1..I6`, `0` starved runs) | PASS |
| G5 | Dual clean-clone sealed-seed reproduction | Two independent GCS clean clones at `282d616` passed `T1` (`180`), `T2` (`70`), `T3` (`400`), `T4` (`180`), `T5` (`40`) — 870 total runs including Verilator RTL — with 5/5 **byte-identical** SHA-256 `results.jsonl` hashes (`V2-logs/g5_dual_clone_repro.md`) | PASS |
| G6 | 13-stage gate & 31+ min Verilator RTL soak | Executed cleanly on Google Cloud Shell with `0` skipped tests (`skipped == 0`) across `simulation/tests/`, `tests/`, and `research_tests/00..15` | PASS |
| G7 | Unified RC freeze package & GitHub CI | `release/AVID_UNIFIED_RC_2026-12-11/`, updated freeze skills, annotated git tag `AVID_UNIFIED_RC_2026-12-11`, and 4/4 GitHub Actions workflows green | PASS |

## 3. Mandatory Simulation-Only & Hardware Boundary

All latency numbers (`17` core BP cycles = `68 ns`, `22` AXI cycles = `88 ns` at a nominal `250 MHz` / `4 ns` clock) and logical error rates in this package come from native Verilator (`--assert`) SystemVerilog co-simulation, QEMU user-mode ARMv7/ARM64 self-tests, and synthetic rotated `[[9,1,3]]` noise generators. No physical FPGA synthesis timing closure, silicon board execution, or `d >= 5` closed-loop hardware claim is made; see `publication/limitations/limitations_ledger.md` and `docs/calibration/RULE_COMPARISON_PREREG.md`.
