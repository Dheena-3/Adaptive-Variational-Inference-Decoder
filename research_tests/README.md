# AVID Research, Bridge Validation & Publication Test Suite (`research_tests/`)

Modular end-to-end validation suite covering Contracts (00), Physical Noise & Canonical Streams (01), Layer 2 V2 Runtime Integration (02), Adaptive Estimation (03), Uncertainty Calibration (04), Weight Projection & Atomic Commit (05), HW/SW Bridge (06), RTL Safety & Decoder (07), Full 5-Layer End-to-End Replay (08), Controlled Scientific Campaign EXP-01..08 (09), Statistical Methodology (10), Performance & Resources (11), Reproducibility & Provenance (12), and Final Publication Evidence Audit (13).

## Directory Structure & Execution Phases

| Phase | Category Directory | Purpose & Scope |
| :--- | :--- | :--- |
| Phase A | `00_contracts/` | JSON Schema & cross-layer data contract verification across L1–L5 |
| Phase A | `01_stimulus_and_noise/` | Bridge 1: Deterministic replay, binary headers, truth isolation, spatial correlation |
| Phase A | `02_v2_runtime_integration/` | Bridge 2: 82-D feature parity, permutation rejection, state reset, SHA-256 fingerprint |
| Phase A | `03_adaptive_estimation/` | Bridge 3: Posterior bounds, Fisher covariance, L-BFGS convergence & gradient checks |
| Phase B | `04_calibration/` | Bridge 4: CalibrationEngine isolation, shot budget behavior, staleness & leakage blocking |
| Phase B | `05_weight_projection_and_commit/` | Bridge 5: Q7.8 monotonic clipping, shadow/active commit acks & rollback safety |
| Phase B | `06_hardware_software_bridge/` | Bridge 6: Co-sim socket AXI/MMIO roundtrip & malformed frame rejection |
| Phase B | `07_rtl_safety_and_decoder/` | Bridge 7: Standalone RTL reference equivalence (`5*K+2` cycle law), reset recovery |
| Phase C | `08_end_to_end/` | Matched byte-stream C0 Static / C1 Adaptive V2 / C2 Calibrated V2 daemon replay |
| Phase C | `09_scientific_experiments/` | Controlled experiments `EXP-01..08` + calibration budget sweep `{0..1024}` |
| Phase D | `10_statistical_validation/` | Clopper-Pearson CIs, paired Wilcoxon, bootstrap CIs, Holm-Bonferroni family-wise control |
| Phase D | `11_performance_and_resources/` | C++ V2 inference latency, calibration scaling, daemon fast-path cycle & memory budgets |
| Phase D | `12_reproducibility_and_provenance/` | Bit-exact seed replay, checkpoint fingerprint agreement, raw JSONL sum reconciliation |
| Phase D | `13_publication_evidence/` | Final integrity check of JSON artifacts, plots, markdown hygiene, and claim mapping |

Shared infrastructure:
- `common/` (`paths.py`, `stats_utils.py`, `plot_style.py`)
- `schemas/` (`syndrome_event`, `truth_record`, `observation_v2`, `posterior_update`, `calibration_record`, `commit_request`, `commit_ack`, `correction_record`)
- `suites/` & `tests/test_publication_gate_suite.py` (Groups A, B, C, E, F & BM3/BM4 300-DPI figures)

## Claim-to-Test Traceability Matrix

| Paper / Architectural Claim | Primary Evidence Modules | Key Gate Artifact |
| :--- | :--- | :--- |
| Identical physical noise replay across C0/C1/C2 without truth leakage | `01_stimulus_and_noise`, `08_end_to_end` | `01_stimulus_and_noise/test_stimulus_and_noise.py` |
| Active L3 runtime executes 82-D V2 LSTM checkpoint (`SHA-256` verified) | `02_v2_runtime_integration`, `08_end_to_end` | `08_end_to_end/test_end_to_end_system.py` |
| Dual-timescale slow calibration/estimation never blocks fast RTL BP path | `06_hardware_software_bridge`, `09_scientific_experiments`, `11_performance_and_resources` | `EXP-07`, `group_e_rtl_correctness.json` |
| Auditable Layer 3 calibration feeds Q7.8 weight projection with isolation guards | `04_calibration`, `05_weight_projection_and_commit` | `04_calibration/test_calibration_module.py` |
| Significant LER improvement under correlated & drifting noise (`p_holm < 0.05`) | `09_scientific_experiments`, `10_statistical_validation` | `results/json/scientific_campaign_summary.json` |
| Calibration budget scaling (`0..1024` shots) improves posterior & LER | `09_scientific_experiments` (`EXP-05`) | `results/figures/fig_campaign_calibration_budget.png` |
| Bit-exact reproducibility & zero unbacked report claims | `12_reproducibility_and_provenance`, `13_publication_evidence` | `results/jsonl/scientific_campaign_trials.jsonl` |

## One-Command End-to-End Publication Gate

Run from repository root:

```bash
bash run_publication_gate.sh --clean
```

To run modular pytest categories selectively after initial build:

```bash
cd research_tests
pytest -m "contract or integration"
pytest -m scientific
pytest -m publication
```
