# AVID V2 System Architecture & Engineering Scope

1. **Layer 1 (`simulation/`):** Deterministic noise and syndrome stream generator (`simulation/stimulus/canonical_stream.py`) writing binary `0xAAEC0001` Stage-6 containers (`16`-byte header + 64-bit wire packets) with strict physical truth isolation (`TruthRecord` never passed to inference or decoder paths).
2. **Layer 2 (`training/`, `deployment/cpp/`):** 82-dimensional observation schema (`ObservationBuilder`) consumed identically in Python (`R2D2Network`) and C++17 (`avid::deployment::R2D2Runtime`) with SHA-256 checkpoint verification (`checkpoints/v2/r2d2_v2_trained.bin`).
3. **Layer 3 (`layer3/`, `software/src/`):** Dual-timescale slow adaptive estimation (`SequentialPosteriorEstimator` / 16-state DP L-BFGS), Layer 3 calibration interface (`layer3/inference/calibration.py`), Q7.8 LLR weight projection, and active controller (`avid_daemon --controller-mode avid_r2d2 --controller-model-version 2`).
4. **Layer 4 (`emulator/verilator/`, `emulator/bridge/`):** HAL, MMIO registers, AXI-Stream bridge (`avid_cosim_bridge`), and QEMU user/system host-twin builds (`emulator/qemu/`).
5. **Layer 5 (`firmware/rtl/`, `firmware/formal/`):** SystemVerilog QEC belief-propagation decoder (`aa_qec_top.sv` + SVA commit invariants) executed under Verilator `--assert`.
