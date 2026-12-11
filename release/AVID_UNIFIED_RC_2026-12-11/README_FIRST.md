# AVID_UNIFIED_RC_2026-12-11 — Reproduction & Release Guide

## Overview

`AVID_UNIFIED_RC_2026-12-11` is the unified end-to-end release candidate for the rotated `[[9,1,3]]` CSS Adaptive Variational Inference Decoder (AVID V2) across all five architectural layers (Layer 1 stimulus and exact oracles, Layer 2 82-D R2D2 V2 controller, Layer 3 Bayesian estimator + calibration + causal commit queue, Layer 4 co-simulation bridge + ARM/ARM64 QEMU guests, and Layer 5 native 250 MHz SystemVerilog RTL).

See `INDEX.md` for the complete directory map and `FREEZE_MEMO.md` for G1–G7 acceptance status and scope boundaries.

## Environment Requirements

- Linux x86_64 with GCC/G++ (`>= 12`), CMake (`>= 3.16`), GNU Make
- Native Verilator (`>= 5.020`, with `--assert` enabled)
- Cross-compilers & emulators: `g++-arm-linux-gnueabihf`, `g++-aarch64-linux-gnu`, `qemu-user`, `qemu-user-static`
- Python `>= 3.10` with packages in `dependencies/requirements.txt` (`numpy`, `scipy`, `pyyaml`, `pytest`, `matplotlib`)
- Determinism settings: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026`

## 1. Build & Quick Smoke Verification

```bash
cmake -S software -B software/build_native -DCMAKE_BUILD_TYPE=Release
cmake --build software/build_native -j"$(nproc)"
./software/build_native/test_baseline_suite
./software/build_native/avid_daemon --self-test \
  --controller-mode avid_r2d2 --controller-model-version 2 \
  --checkpoint checkpoints/v2/r2d2_v2_trained.bin

AVID_REQUIRE_NATIVE_VERILATOR=1 bash emulator/verilator/build.sh
./emulator/verilator/models/standalone_rtl_tb
```

Expected smoke output:
- `[ALL C++ BASELINE TESTS PASSED]` (including 64-entry causal commit queue and 32-state hybrid calibration gradient/fit)
- `[avid_daemon] Self-test passed` with V2 `82`-D checkpoint fingerprint `4ac023567ee12819...`
- `[Verilator M1] Standalone RTL test passed` (`K=3` -> `17` core cycles / `22` AXI cycles, `ref_mismatches=0`)

## 2. Full 13-Stage End-to-End Publication Gate & 31-Minute RTL Soak

```bash
# Clean 13-stage publication gate (Verilator RTL, ARM/ARM64 QEMU, 400+ zero-skip unit/integration tests,
# EXP-01..EXP-11, S1-S8 protocol, Group A/B/C/E/F/BM3/BM4, Sachin V2 suite T1..T5/F10/Task25/recheck, V2-logs)
bash run_publication_gate.sh --clean --require-clean-git --soak-seconds 0

# Continuous >= 30-minute native Verilator RTL + C++ daemon long-horizon soak
AVID_REQUIRE_LONG_SOAK=1 python3 research_tests/09_scientific_experiments/run_long_horizon_sim_soak.py \
  --duration-seconds 1860 --require-clean
```

## 3. G5 Dual Clean-Clone Sealed-Seed Evaluation

```bash
# Clone A & Clone B independent clean builds + T1..T5 evaluation (--expect fixed, --layer1-stim, --include-rtl)
bash run_scripts/run_g5_dual_repro.sh --mode single --clone-dir <CLONE_A> --out-dir <OUT_A> --frozen-commit <FROZEN_SHA>
bash run_scripts/run_g5_dual_repro.sh --mode single --clone-dir <CLONE_B> --out-dir <OUT_B> --frozen-commit <FROZEN_SHA>
bash run_scripts/run_g5_dual_repro.sh --mode compare --out-a <OUT_A> --out-b <OUT_B>
```

## Expected Release Artifacts

- `RELEASE_MANIFEST.json`: Exact source/results SHAs, R2D2 V2 checkpoint SHA-256, tool versions, controller modes, and hardware boundary.
- `RESULTS/manifest.csv`: SHA-256 inventory of campaign JSON/JSONL/tables, statistical reports, G5 dual-clone hash report, waveforms, and 300-DPI plots.
- `V2-logs/`: Aggregated verification logs, verdicts (`T1..T5`, `F10`, `Task25`, `recheck`, `g5_dual_clone_repro.md`), and plots.
- `research_tests/results/`: Raw immutable trial JSONL, processed campaign/S1–S8 statistics, waveforms, and figures.
