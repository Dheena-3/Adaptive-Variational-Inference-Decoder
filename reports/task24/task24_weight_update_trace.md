# Task 24: Weight Update Source-to-RTL Trace

## 1. Objective
Trace the weight update path from software/HAL to RTL and verify commit accounting, synchronization, and simulation timing.

## 2. Software-to-HAL Path
File: software/src/hal/simulation_backend.cpp

The function avid_hal_write_weights_and_commit:
- Writes 9 X weights at addresses 0x000–0x020.
- Writes 9 Z weights at addresses 0x024–0x044.
- Writes COMMIT at 0x048.
- Increments commit_operations.
- Reads EPOCH at 0x050.
- Does not explicitly poll STATUS at 0x04C.

## 3. RTL Commit Synchronization
File: firmware/rtl/config/weight_map_reg.sv

The active weight bank is updated when swap_pending && bp_ready_in is true.

File: firmware/rtl/top/aa_qec_top.sv

bp_idle_int = bp_x_ready & bp_z_ready.

File: firmware/rtl/decoder/bp_engine.sv

bp_ready = (state == ST_IDLE).

Therefore, the RTL source supports an idle-gated atomic weight-bank swap.

## 4. Aggregate Commit Reconciliation
- Initial boot commits: 1
- Adaptive epoch commits: 5
- Reset-cleared commits: 0
- Total weight-bank commits: 6
- Epoch commit reconciled: true
- Final RTL epoch count: 6

Aggregate accounting: 1 + 5 - 0 = 6.

## 5. Simulation Timebase
- Simulator: Verilator C++ RTL
- Clock mode: deterministic
- Clock period: 4 ns
- Final simulation cycle: 43670
- Final simulation time: 174680 ns
- Native Verilator compiled: true

Calculation: 43670 × 4 ns = 174680 ns.

## 6. Timing Metrics
- BP core mean: 23.25 cycles
- BP core minimum: 17 cycles
- BP core maximum: 27 cycles
- BP core latency at 250 MHz: 93 ns
- AXI ingress/egress overhead: 5 cycles
- AXIS total mean: 28.25 cycles
- AXIS total latency at 250 MHz: 113 ns

These are simulation-derived measurements, not physical FPGA timing measurements.

## 7. Limitations
The transaction log contains six COMMIT writes and six EPOCH reads, with zero STATUS reads.

All six logged EPOCH read data values are zero. Individual EPOCH readback correctness is therefore unverified.

Aggregate commit reconciliation does not establish individual readback correctness.

## 8. Final Assessment
The software-to-HAL-to-RTL weight update path was traced. The RTL source supports an idle-gated atomic weight-bank swap. Aggregate commit accounting reconciles to six commits, and the simulation timebase is consistent.

Individual EPOCH readback verification is documented as a limitation. Physical FPGA timing was not measured.
