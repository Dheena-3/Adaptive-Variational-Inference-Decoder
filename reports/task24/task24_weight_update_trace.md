# Task 24: Trace One Weight Update from Source Round to RTL Commit

## 1. Objective
Trace a weight update from software to RTL commit.
Verify the shared simulation timebase, absence of mid-decode
weight commits, and provenance of timing measurements.

## 2. Software-to-HAL path
File: software/src/hal/simulation_backend.cpp

- Writes nine X weights to shadow registers.
- Writes nine Z weights to shadow registers.
- Issues COMMIT at address 0x048.
- Reads EPOCH at address 0x050.
- Returns the epoch through epoch_out.

## 3. RTL synchronization
Files:
- firmware/rtl/config/weight_map_reg.sv
- firmware/rtl/top/aa_qec_top.sv
- firmware/rtl/decoder/bp_engine.sv

Findings:
- BP engine reports ready when state == ST_IDLE.
- Top level combines X and Z readiness.
- Weight map swaps active weights only when
  swap_pending && bp_ready_in.
- Epoch counter increments after the active-bank swap.

Conclusion:
The RTL source supports the conclusion that active weights
are not swapped while either BP engine is decoding.

## 4. Commit reconciliation
Run: avid_v1_integration_20261128_154040_s2026

Initial boot commits: 1
Adaptive commits: 5
Reset-cleared commits: 0
Total software commits: 6
Final RTL epoch count: 6
Software reconciliation: PASS

1 + 5 - 0 = 6

## 5. Shared simulation timebase
Simulator: verilator_c++_rtl
Clock mode: deterministic
Clock period: 4 ns
Final simulation cycle: 43670
Final simulation time: 174680 ns

43670 * 4 ns = 174680 ns

## 6. Timing measurements
Mean BP core cycles: 23.25
Minimum BP core cycles: 17
Maximum BP core cycles: 27
Mean BP core latency: 93 ns at 250 MHz
AXI ingress/egress overhead: 5 cycles
Mean AXIS total cycles: 28.25
Mean AXIS total latency: 113 ns at 250 MHz

These are simulation-derived timing figures, not physical
FPGA timing measurements.

## 7. Limitations
- HAL does not explicitly poll STATUS after COMMIT.
- Transaction log shows EPOCH read data as 0x00000000
  for all six reads.
- Aggregate epoch reconciliation passes, but individual
  epoch readback correctness is not established.
- No physical FPGA timing measurement was performed.

## 8. Final assessment
The software-to-RTL weight-update path, idle-gated atomic
swap, shared simulation timebase, and aggregate epoch
reconciliation were verified.

Task 24's main objective is demonstrated, with individual
epoch readback verification documented as a limitation.
