# AVID Layer 1–5 Integrated Validation Report

This report summarizes the integrated verification suites for **Layer 1** (`layer1-noise-stimulus`), **Layer 2** (`layer2-r2d2-training-deploy`), **Layer 3** (`layer3-slow-loop-software`), **Layer 4** (`layer4-cosim-bridge-emu`), and **Layer 5** (`layer5-fpga-rtl-decoder`) merged onto the full `AVID_EPJ_Patches` baseline.

---

## 1. Layer 1 — Code Model, 7-Stage Noise Framework, Measurement Noise & Packet Codec

### Scope
- Canonical rotated `d=3` CSS code model (`Hx.json`, `Hz.json`, Tanner tables, coordinates)
- 16-PD truncated-Gaussian library (`evaluate_pd_contract`), 100s persistent assignment, 10 Hz synchronized multi-generator sampling, $K=4$ multi-cluster AR(1) $ZZ$ crosstalk (`CANONICAL_12_PAIRS`), Pauli XOR / Bernoulli union composition
- Stage 5 dynamic measurement-noise generator & Markov sticky / dropout validity / observation delay model
- Stage 6 stratified dataset generator & Stage 7 exact 32-state Joint-DP distribution oracle
- `AVID-SYNDROME-PACKET-V1` 64-bit packet codec (`0xAAEC0001` stream)

### Inputs (IP) & Outputs (OP) Validated
- **IP**: `configs/noise_framework/framework_v1.yaml`, `pd_profiles_16.yaml`, `stage5_measurement_imperfections.yaml`, `architecture/code_model/*.json`, `master_seed`, `duration`
- **OP**: `CompositeNoiseSample` trajectories, physical fault masks `(e_x, e_z)`, measurement-noisy `(s_x, s_z)` + binary validity masks + event/delivery timestamps, packed 64-bit `AVID-SYNDROME-PACKET-V1` words

### Execution & Artifacts
- Runner script: [`scripts/run_layer1.sh`](../../scripts/run_layer1.sh)
- Traceability & audit: [`LAYER1_TEST_SPECIFICATION.md`](LAYER1_TEST_SPECIFICATION.md)
- Canonical publication logs: [`research_tests/logs/`](../../research_tests/logs/)

```bash
bash scripts/run_layer1.sh
```

---

## 2. Layer 2 — R2D2 V2 Syndrome-Conditioned ML Training, Export & C++17 Runtime Parity

### Scope
- Active **V2 (`82`-input)** syndrome-conditioned Dueling-LSTM R2D2 controller (`training/observations/`, `training/models/`, `training/rewards/`, `training/environments/`) plus frozen **V1 (`8`-input)** baseline (`checkpoints/v1/`, `checkpoints/r2d2_v1_trained.*`)
- Multi-format binary (`310,720 B` V2 `.bin`, `157,984 B` V1 `.bin`), JSON, and ONNX checkpoint export (`checkpoints/v2/r2d2_v2_trained.*`) with strict cross-version rejection
- Standalone zero-dependency C++17 runtime (`R2D2Runtime` for V2 82-D and `R2D2RuntimeV1` for V1 8-D) and observation adapter (`deployment/cpp/`)
- Direct standalone C++17 parity and latency harnesses (`tests/parity/cpp_layer2_parity_runner.cpp`, `tests/cpp_layer2_parity_runner.cpp`)

### Inputs (IP) & Outputs (OP) Validated
- **IP**:
  - **V2**: 82-D syndrome-conditioned observation vector (`posterior_mean_21` `[0:21]`, `posterior_logvar_21` `[21:42]`, valid-round $X$/$Z$ syndrome histograms `[42:74]`, 8 temporal/diagnostic telemetry features `[74:82]`) + LSTM state `(h_t, c_t)` + `checkpoints/v2/r2d2_v2_trained.bin`
  - **V1 (preserved)**: 8-feature QEC window observation vector `obs_t` + `(h_t, c_t)` + `checkpoints/r2d2_v1_trained.bin`
- **OP**: `action_id in {0..5}`, `bp_iterations K in {3,4,5}`, `pair_weight_scale gamma`, `state_value`, `q_values[6]`, bounded per-qubit `gain_residuals[9] in [-0.30, +0.30]`, verified to `< 1e-15` Python-to-C++ numerical parity (`95.59 us` mean step latency)

### Execution & Artifacts
- Runner script: [`scripts/run_layer2.sh`](../../scripts/run_layer2.sh)
- Traceability matrix: [`LAYER2_IMPLEMENTATION_TO_TEST_TRACEABILITY.md`](LAYER2_IMPLEMENTATION_TO_TEST_TRACEABILITY.md)
- Canonical publication logs: [`research_tests/logs/`](../../research_tests/logs/)

```bash
bash scripts/run_layer2.sh
```

---

## 3. Layer 3 — Slow-Loop Embedded Software, Joint-DP MAP Solver & Control FSM

### Scope
- Ingress 64-bit packet validator & 4-state DMA ring buffer (`software/src/ingress/`, `software/src/driver/`)
- Exact 16-state Joint-DP likelihood + L-BFGS-B MAP solver + Q7.8 LLR quantizer (`software/src/estimator/`, `software/src/inference/`)
- 16-round sliding-subwindow burst detector + 4-state fault-containment fallback FSM (`software/src/control/`)
- Sequential 21-parameter Bayesian posterior & identifiability interface (`layer3/`) consumed by Layer 2 V2

### Inputs (IP) & Outputs (OP) Validated
- **IP**: `AVID-SYNDROME-PACKET-V1` 64-bit packets, windowed 16-bin histograms `(hist_x[16], hist_z[16])`, telemetry metrics
- **OP**: 21-parameter MAP estimate `theta_hat`, analytic gradient parity, quantized signed Q7.8 LLRs, burst-trigger flag (`<= 20` rounds), fallback FSM decisions, HAL shadow-bank register updates

### Execution & Artifacts
- Runner script: [`scripts/run_layer3.sh`](../../scripts/run_layer3.sh)
- Traceability matrix: [`LAYER3_IMPLEMENTATION_TO_TEST_TRACEABILITY.md`](LAYER3_IMPLEMENTATION_TO_TEST_TRACEABILITY.md)
- Validation reports: [`validation/layer3/reports/`](../../validation/layer3/reports/)

```bash
bash scripts/run_layer3.sh
```

---

## 4. Layer 4 — Hardware-in-the-Loop Co-Simulation Bridge, HAL & Emulators

### Scope
- Cycle-accurate AF_UNIX co-simulation server (`emulator/bridge/src/cosim_bridge_main.cpp`, `include/bridge_protocol.h`) bound directly to Verilator SystemVerilog RTL (`aa_qec_top`)
- Cross-compiled Zynq ARMv7 Cortex-A9 (`arm-linux-gnueabihf`), Kria K26 ARM64 (`aarch64-linux-gnu`), and native x86_64 guest daemons (`avid_hal_guest_daemon`) running under QEMU user-mode emulation (`emulator/qemu/`)
- C11/C++17 ABI-compatible HAL backends (`software/src/hal/`) with atomic shadow-to-active weight commits and `m3_transactions.jsonl` trace logging

### Inputs (IP) & Outputs (OP) Validated
- **IP**: JSONL v1 RPC frames (`session_id`, `transaction_id`, `MMIO_WRITE`, `MMIO_READ`, `SYNDROME_TRANSFER`, `SYNDROME_START`, `SYNDROME_WAIT`, `RESET`, `SHUTDOWN`) and 16-bit AXI4-Stream syndrome beats
- **OP**: Hardware `corr_x`/`corr_z` corrections, `accepted_cycle`/`completed_cycle`, `epoch_irq` events, deterministic `m3_transactions.jsonl` & `--metrics-out` summaries across `223/223` canonical cases (`G1..G8` PASS)

### Execution & Artifacts
- Runner script: [`scripts/run_layer4.sh`](../../scripts/run_layer4.sh)
- Traceability matrix: [`LAYER4_IMPLEMENTATION_TO_TEST_TRACEABILITY.md`](LAYER4_IMPLEMENTATION_TO_TEST_TRACEABILITY.md)
- Detailed report: [`validation/layer4/reports/layer4_validation_report.md`](../../validation/layer4/reports/layer4_validation_report.md)

```bash
bash scripts/run_layer4.sh
```

---

## 5. Layer 5 — 250 MHz SystemVerilog FPGA RTL Decoder & Unified E2E Publication Gate

### Scope
- Synthesizable SystemVerilog RTL fast-path decoder hierarchy (`firmware/rtl/`: `aa_qec_top.sv`, `axis_ingress_tap.sv`, `axis_syndrome_rx.sv`, `weight_map_reg.sv`, `bp_engine.sv`, `check_node_minsum.sv`, `axis_correction_tx.sv`) with bound SVA assertions (`firmware/formal/assertions/sva_weight_commit_assertions.sv`)
- Isolated packet latencies at `250.0 MHz` (`4.0 ns` clock): $L_{\text{core}}(K) = 2 + 5K$ / $L_{\text{axis}}(K) = 7 + 5K$ (`CFG_OSD_MODE` 0/1) and $L_{\text{core}}(K) = 4 + 5K$ / $L_{\text{axis}}(K) = 9 + 5K$ (`CFG_OSD_MODE` 2)
- Full 5-layer end-to-end orchestration (`scripts/run_all_5_layers.sh`, `run_end_to_end.sh`) and closed-loop publication gate suite (`research_tests/`)

### Execution & Artifacts
- Layer 5 runner: [`scripts/run_layer5.sh`](../../scripts/run_layer5.sh) (`200/200` canonical cases, `G1..G8` PASS)
- End-to-end orchestration: [`run_publication_gate.sh`](../../run_publication_gate.sh), [`run_end_to_end.sh`](../../run_end_to_end.sh) and [`scripts/run_all_5_layers.sh`](../../scripts/run_all_5_layers.sh)
- Traceability & architecture: [`LAYER5_IMPLEMENTATION_TO_TEST_TRACEABILITY.md`](LAYER5_IMPLEMENTATION_TO_TEST_TRACEABILITY.md), [`LAYER5_RTL_README.md`](LAYER5_RTL_README.md)

```bash
bash scripts/run_layer5.sh
```
