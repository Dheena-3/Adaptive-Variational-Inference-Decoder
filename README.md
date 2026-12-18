# AVID — End-to-End 5-Layer Orchestration, Reproducibility & Latest Results

**Adaptive Variational Inference Decoder (AVID)** is an uncertainty-aware, dual-timescale adaptive decoding architecture for the rotated $[[9,1,3]]$ Calderbank–Shor–Steane (CSS) surface code under non-stationary and spatially correlated ($ZZ$ crosstalk, telegraph TLS, burst, and readout-dropout) noise.

This branch (`AVID_EPJ_Patches`) hosts the complete **synthesizable `250 MHz` SystemVerilog RTL decoder (`aa_qec_top`)**, the **closed-loop full-system zero-skip 13-stage publication-gate suite, VCD waveforms, tables & 300-DPI figures (`research_tests/results/`, `V2-logs/`)**, the **canonical test suites (`simulation/tests/`, `tests/`, `research_tests/`, `verification/sachin/roadmap/`)**, and the **unified end-to-end runners (`run_publication_gate.sh`, `run_end_to_end.sh`, `run_scripts/`)**.

- **Current Milestone & Release Candidate (`M2`, Dec 14–18, 2026):** `AVID_UNIFIED_RC_2026-12-18` (bundle: [`release/AVID_UNIFIED_RC_2026-12-18/`](release/AVID_UNIFIED_RC_2026-12-18/README_FIRST.md); dataset/WP1–WP5 verified at `d20b623`)
- **Prior Baseline Milestone (`M1`, Dec 5–11, 2026):** `AVID_UNIFIED_RC_2026-12-11` (`dbe08b9`; 13-stage RTL/QEMU gate & G5 dual clean-clone proof, atop `d79a3e9` / `cab84bf`)
- **Frozen R2D2 V2 Checkpoint (`310,720 B`) SHA-256:** `4ac023567ee12819a8a2ebf62587614c938853692fe8c801c1f50a8aa45da8da`
- **Week 14–18 Dataset & Qualification Reports (`M2`):** [`dataset/README.md`](dataset/README.md), [`AVID_DQ_FINAL_CONSOLIDATED_REPORT.md`](dataset/reports/AVID_DQ_FINAL_CONSOLIDATED_REPORT.md), [`WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md`](dataset/wp4_google_external_validation/reports/WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md), [`WP5_SIX_MODEL_ABLATION_REPORT.md`](dataset/wp5_six_model_ablation/reports/WP5_SIX_MODEL_ABLATION_REPORT.md)
- **Publication Gate Report (`M1`):** [`research_tests/results/AVID_Publication_Gate_Report.md`](research_tests/results/AVID_Publication_Gate_Report.md)
- **Statistical & Confirmatory S1–S8 Reports:** [`research_tests/results/reports/AVID_Statistical_Report.md`](research_tests/results/reports/AVID_Statistical_Report.md), [`research_tests/results/reports/AVID_Statistical_Acceptance_Report.md`](research_tests/results/reports/AVID_Statistical_Acceptance_Report.md), [`research_tests/results/tables/campaign_statistical_table.csv`](research_tests/results/tables/campaign_statistical_table.csv)
- **End-to-End Runner & V2 Archive Index:** [`run_scripts/README.md`](run_scripts/README.md), [`V2-logs/v2_logs_manifest.json`](V2-logs/v2_logs_manifest.json)
- **Dedicated Layer 5 RTL Architecture Doc:** [`docs/traceability/LAYER5_RTL_README.md`](docs/traceability/LAYER5_RTL_README.md)
- **Consolidated Traceability Reports:** [`docs/traceability/report.md`](docs/traceability/report.md)

---

## 1. 5-Layer Architecture Orchestration (in Brief)

At runtime, AVID separates **continuous deterministic fast-loop decoding** (`250 MHz` nominal clock, `88.0 ns` @ $K=3$ in Mode 0/1 and `136.0 ns <= 300.0 ns` @ $K=5$ in Mode 2 for isolated decodes with no queued input and `m_axis_correction_tready=1`) from **slower windowed Bayesian estimation and recurrent control** (`10 ms` epochs, $W_{\min}=64$ valid rounds). **Layer 2** is trained offline, while online closed-loop adaptation flows **`Layer 1 → Layer 3 → Layer 2 → Layer 4 → Layer 5`**:

```text
[Offline Training]
  Layer 1/3 Trajectories + Q7.8 Decoder-in-Loop ──► Layer 2 (BPTT) ──► r2d2_v2_trained.bin (310,720 B)

[Online Dual-Timescale Execution]
  ┌───────────────────────────┬─────── Fast Path (AXI4-Stream, 250 MHz, 0.0 ns stall) ───────────────────────┐
  │ Layer 1: 7-Stage Noise &  │                                                                              ▼
  │ Syndrome Stimulus         ├──► non-blocking axis_ingress_tap ──► Layer 3: Sequential Bayesian   ──► Layer 5: SystemVerilog
  │ ([[9,1,3]] CSS, 0xAAEC0001│    (drops on DMA backpressure;       Inference & Safety FSM             Q7.8 Min-Sum BP + OSD-0
  │  64-bit syndrome frames)  │     never stalls fast decoder)       (16-state DP, rank-9/null-12       (`aa_qec_top.sv` + SVA)
  └───────────────────────────┘                                       Laplace posterior, W >= 64)            ▲
                                                                                │                            │
                                                                    Layer3PosteriorPacket                    │ Atomic shadow->active
                                                                    (21 mean + 21 log-var +                  │ Q7.8 weight bank swap
                                                                     32 X/Z hist + 8 telemetry = 82-D)       │ (`bp_ready_in` gated)
                                                                                ▼                            │
                                                                     Layer 2: C++17 R2D2 V2 Runtime ──► Layer 4: Co-Sim Bridge
                                                                     (64-unit Dueling LSTM, 95.59 μs;    (`AF_UNIX` JSON RPC v1,
                                                                      outputs K, γ, filter, g_q)          QEMU ARM/ARM64 <-> RTL)
```

| Layer | Dedicated Branch | Core Responsibility & Interface Contract |
| :--- | :--- | :--- |
| **Layer 1** | `layer1-noise-stimulus` | **7-Stage Noise & Syndrome Generator:** Non-stationary single-qubit drift, $K=4$-cluster $ZZ$ crosstalk (`CANONICAL_12_PAIRS`), RTN TLS, bursts, sticky Markov readout errors, and detector dropouts (`VALID` bit 0); emits 64-bit `AVID-SYNDROME-PACKET-V1` (`0xAAEC0001`) streams and exact 32-state $P(s,\ell\mid\theta)$ oracle distributions. |
| **Layer 2** | `layer2-r2d2-training-deploy` | **Recurrent R2D2 V2 Controller (Offline Train + Online C++17):** Consumes strictly non-leaky `82`-D syndrome-conditioned observations (`38,672` trainable parameters; `38,836` serialized `float64`s) in zero-dependency C++17 (`95.59 μs`/step, $<10^{-15}$ Python/C++ parity) to output $K \in \{3,4,5\}$, pair-correlation scale $\gamma$, filter responsiveness, fallback, and bounded per-qubit LLR gains $g_q \in [-0.30,+0.30]$. |
| **Layer 3** | `layer3-slow-loop-software` | **Embedded Slow-Loop Bayesian Inference & Safety Plane:** Validates ingress packets (`W_min = 64`), executes 16-state Joint-DP likelihood + analytical SVD ($\operatorname{rank}(J)=9, \dim\ker(J)=12$) + coupler-prior Laplace posterior calibration (`Layer3PosteriorPacket`), 16-round burst detector, 4-state safety FSM (`NORMAL_ADAPTIVE`, `HOLD_LAST_GOOD`, `SAFE_STATIC_PRIOR`, `DEGRADED_BYPASS`), and clamped signed Q7.8 LLR quantization (`[64, 12288]`). |
| **Layer 4** | `layer4-cosim-bridge-emu` | **Deterministic Hardware-in-the-Loop Co-Sim Bridge:** Connects embedded C11/C++17 HAL software (including cross-compiled QEMU ARMv7 Cortex-A9 & ARM64 Cortex-A53 guests) to native Verilator RTL (`Vaa_qec_top`) via `AF_UNIX` JSON RPC v1 (`RESET`, `MMIO_WRITE`, `MMIO_READ`, `SYNDROME_TRANSFER`) with durable `m3_transactions.jsonl` logging. |
| **Layer 5** | `layer5-fpga-rtl-decoder` | **Synthesizable `250 MHz` SystemVerilog Decoder Core:** Multiplier-free Q7.8 normalized min-sum BP (`check_node_minsum.sv`, `bp_engine.sv`) + inline/post-BP OSD-0 (`aa_qec_top.sv`), non-blocking `axis_ingress_tap.sv`, triple-buffered AXI4-Lite shadow/snapshot/active weight registers (`0x000..0x144`), and bound SVA (`sva_weight_commit_assertions.sv`) with cycle laws $L_{\mathrm{core}}(K)=2+5K$, $L_{\mathrm{axis}}(K)=7+5K$ (`CFG_OSD_MODE` `0`/`1`) and $L_{\mathrm{core}}(K)=4+5K$, $L_{\mathrm{axis}}(K)=9+5K$ (`CFG_OSD_MODE` `2`; `19` core / `24` AXI cycles @ $K=3$). |

---

## 2. Reproducibility & Environment Setup

### 2.1 System & Python Prerequisites (Ubuntu / Debian / Cloud Shell)

```bash
# 1. Install native C/C++, Verilator (>= 5.0), QEMU + ARM/ARM64 cross-toolchains, and Python deps
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake g++ verilator qemu-user \
  gcc-arm-linux-gnueabihf g++-arm-linux-gnueabihf \
  gcc-aarch64-linux-gnu g++-aarch64-linux-gnu \
  python3 python3-pip python3-numpy python3-scipy python3-yaml python3-pytest python3-matplotlib

# 2. Deterministic single-thread BLAS/OpenMP execution
export PATH="$HOME/.local/bin:$HOME/.local/verilator/bin:$HOME/.local/avid-toolchains/usr/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

### 2.2 Multi-Branch & Unified Provenance Integrity

`AVID_EPJ_Patches` integrates all 5 layers plus `research_tests/`, `run_scripts/`, `V2-logs/`, and the V2 `verification/sachin/roadmap/` suite under strict `C_code -> C_results` provenance separation (`research_tests/common/provenance.py`). Historical layer branches remain recorded below alongside the unified Dec 10 gate:

| Layer / Suite | Git Branch / Location | Verified Commit | Key Provenance Artifact |
| :--- | :--- | :---: | :--- |
| **Layer 1** | `layer1-noise-stimulus` | `809c359` | `configs/noise_framework/framework_v1.yaml` (`95/95` pytest) |
| **Layer 2** | `layer2-r2d2-training-deploy` | `f1cf5d5` | `checkpoints/v2/r2d2_v2_trained.bin` (`SHA-256: 4ac02356...da8da`) |
| **Layer 3** | `layer3-slow-loop-software` | `b49d0ea` | `validation/layer3/runs/full_layer3_v1/acceptance/gate_evaluation.json` |
| **Layer 4** | `layer4-cosim-bridge-emu` | `190b206` | `validation/layer4/runs/remediated_full_layer4_v1/acceptance/gate_evaluation.json` |
| **Layer 5** | `layer5-fpga-rtl-decoder` | `d3159f3` | `validation/layer5/runs/remediated_full_layer5_v1/manifests/rtl_build_provenance.json` |
| **Unified Publication Gate & Soak** | `AVID_EPJ_Patches` (`./research_tests/`, `./V2-logs/`) | `d79a3e9` (`C_results`: `cab84bf`) | `research_tests/results/json/publication_gate_master_summary.json` |

```bash
# Quick clone of this unified branch on a clean machine:
git clone -b AVID_EPJ_Patches https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder.git avid
cd avid
```

---

## 3. Proper Run Commands

### 3.1 Canonical 13-Stage Publication Gate (`run_publication_gate.sh` / `run_end_to_end.sh`)

[`run_end_to_end.sh`](run_end_to_end.sh) delegates directly to [`run_publication_gate.sh`](run_publication_gate.sh) (zero-skip enforced via JUnit XML):

```bash
# Canonical clean 13-stage publication gate (--soak-seconds 0; includes Stage 11c Sachin V2 suite + V2-logs)
bash run_publication_gate.sh --clean --require-clean-git --soak-seconds 0
# (or via convenience wrappers:)
bash run_end_to_end.sh --clean --require-clean-git
bash run_scripts/run_all_tests.sh

# Full clean 13-stage gate INCLUDING the 31-minute (1860s) continuous Verilator RTL + daemon soak
bash run_publication_gate.sh --clean --require-clean-git --long-horizon

# Standalone 31-minute Verilator RTL soak + post-soak verification (from run_scripts/)
bash run_scripts/run_long_soak_31m.sh
```

### 3.2 Modular & Benchmark Suite Wrappers (`run_scripts/`, `research_tests/`, `verification/sachin/`)

See [`run_scripts/README.md`](run_scripts/README.md) for the complete 21-script one-line index:

```bash
# ── Stage-by-stage publication & statistical runners ──
bash run_scripts/run_unit_and_qemu_tests.sh        # C++ baseline, ARM Cortex-A9 + AArch64 QEMU, 411/411 zero-skip pytest
bash run_scripts/run_rtl_tests.sh                  # Native Verilator RTL + co-sim bridge transactions
bash run_scripts/run_scientific_campaign.sh        # EXP-01..EXP-11 (1,408 trials) + campaign statistical analyzer
bash run_scripts/run_s1_s8_protocol.sh             # S1-S8 confirmatory statistical protocol (N_conf=48, P1-P7)
bash run_scripts/run_groups_and_modular_suites.sh  # Group A/B/C/E/F/BM3/BM4 RTL suites + fig01-fig06 + 79/79 00..15 pytest

# ── Sachin V2 pipeline verification & manifest/matrix harness ──
bash run_scripts/run_sachin_v2_all.sh              # exact_model, selftest, T1, T2 stock, T3, T5 RTL (I1-I6), F10, Task25, recheck
python3 verification/sachin/roadmap/pipeline_tests/matrix.py --repo . --frozen-commit <HASH> --out /tmp/pt_out --dry-run

# ── Closed-loop publication gate & 5-layer master bundler ──
bash research_tests/run_research_tests.sh --rebuild-rtl
bash scripts/run_all_5_layers.sh --clean
```

### 3.3 Week 14–18 Dataset Qualification, Google Validation & 6-Model Ablation (`M2` / GCS)

```bash
# 1. Pure Layer-1 AVID-DQ dataset (96 trajectories x 4,096 rounds; 31m GCS run) + WP1-WP3 + pytest
bash run_scripts/run_avid_dq.sh

# 2. WP4 external validation against Google Sycamore (Bauxitiego/surface-code-syndromes, T1-T5)
bash run_scripts/run_wp4_google_validation.sh

# 3. WP5 frozen 6-model ablation (MLP, LSTM, ST-Transformer, GNN, DQN, R2D2 + baselines)
bash run_scripts/run_wp5_six_model_ablation.sh

# 4. Rebuild AVID_UNIFIED_RC_2026-12-18 SHA-256 release manifests
python3 scripts/package_unified_rc.py --release-tag AVID_UNIFIED_RC_2026-12-18 --code-commit <C_CODE_SHA> --results-commit <C_RESULTS_SHA>
```

---

## 4. Latest Verified Results

### 4.1 5-Layer Integration Verification Summary (`validation/`)

| Layer | Branch | Checks / IDs | Key Measured Audit Metric | Status |
| :--- | :--- | :---: | :--- | :---: |
| **Layer 1 — Noise & Stimulus** | `layer1-noise-stimulus` | `95 / 95` pytest | `6,000` samples (`10 min` @ `10 Hz`) \| $ZZ$ PC1 `95.8% → 34.1%` ($k_{95\%}=13$) \| `100%` parity | **PASS** |
| **Layer 2 — R2D2 V2 82-D Deploy** | `layer2-r2d2-training-deploy` | `32 / 32` pytest | `-6.74%` held-out mixture LER \| Py/C++17 $\max\|\Delta Q\| = 8.88\times 10^{-16}$ \| `95.59 μs`/step | **PASS** |
| **Layer 3 — Slow-Loop Software** | `layer3-slow-loop-software` | `243 / 243` (`257 / 257` ASan+UBSan) | `G1–G10` PASS (`rc=0`) \| DP $<10^{-14}$ vs. $2^{21}$ exact \| $\operatorname{rank}(J)=9, \dim\ker(J)=12$ | **PASS** |
| **Layer 4 — Co-Sim Bridge & QEMU** | `layer4-cosim-bridge-emu` | `223 / 223` IDs | `G1–G8` PASS \| `1,556,693` Verilator RTL cycles \| ARM Cortex-A9 & ARM64 Cortex-A53 lockstep | **PASS** |
| **Layer 5 — FPGA RTL Decoder** | `layer5-fpga-rtl-decoder` | `200 / 200` IDs | `G1–G8` PASS \| `617,521` Verilator RTL cycles \| `0 / 3,840` Q7.8 mismatches \| `0` commit stalls | **PASS** |

### 4.2 Minimum Publication Gate & Paired Closed-Loop RTL Results (`research_tests/`, verified at `d79a3e9`)

- **Zero-Skip Gate Pytest Totals:** `411 / 411` core unit/simulation tests (`Stage 6b`, `0` skipped), `79 / 79` modular `00..15` tests (`Stage 12–13` & post-soak, `0` skipped), and `6 / 6` acceptance gate tests (`research_tests/tests/test_publication_gate_suite.py`).
- **Total Native Verilator RTL Clock Cycles Simulated in Publication Gate:** `11,262,138` cycles (`aa_qec_top.sv` + bound `sva_weight_commit_assertions.sv` @ nominal `250 MHz`, Verilator `5.020-1`).

| Benchmark ID & Paired Comparison | Paired Seeds ($N$) | Mean $\Delta\text{LER}$ | Relative LER Change | 95% Bootstrap CI (%) | Paired-$t$ $p$-value | Wilcoxon $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A5` Unseen OOD Noise Families (4 families): AVID vs. Static `B0`** | `96` | `0.01561` | **`-9.76%`** | `[-11.63%, -7.97%]` | `4.41e-19` | `2.21e-15` |
| **`B5` Held-Out Evaluation (`655,360` shots): AVID V2 vs. Static `B0`** | `32` | `0.00397` | **`-5.95%`** | `[-8.92%, -2.96%]` | `6.00e-04` | `1.40e-03` |
| **`B5` Held-Out Evaluation (`655,360` shots): AVID V2 vs. Memoryless DP** | `32` | `0.00348` | **`-5.25%`** | `[-8.15%, -2.24%]` | `1.60e-03` | `2.90e-03` |
| **`F10` Full-System Verilator RTL (`L1→L3→L2→L5`): AVID V2 vs. Static `B0`** | `24` | `0.01154` | **`-17.19%`** | `[-21.10%, -13.23%]` | `3.44e-08` | `2.34e-05` |
| **`F10` Full-System Verilator RTL (`L1→L3→L2→L5`): AVID V2 vs. Memoryless** | `24` | `0.01092` | **`-16.42%`** | `[-20.72%, -11.93%]` | `6.93e-07` | `3.20e-05` |

![Full-System Closed-Loop RTL & Dual-Timescale Response](research_tests/results/plots/fig05_groupF_full_system_closedloop_and_timescales.png)

### 4.2b Controlled Scientific Campaign (`EXP-01..EXP-11`), `S1–S8` Confirmatory Protocol & 31-Min RTL Soak

- **Scientific Campaign ([`AVID_Statistical_Report.md`](research_tests/results/reports/AVID_Statistical_Report.md)):** `1,408` paired trial rows across `26` comparisons (`Holm-Bonferroni` FWER control over `primary_adaptation` `m=6` & `calibration_budget` `m=5`, trajectory-level BCa 95% CIs, two-sided Wilcoxon signed-rank): `EXP-02` (`+45.84%`, `p=0.000005`), `EXP-03_corr_12` (`+59.75%`, `p=0.000072`), `EXP-04` (`+21.10%`, `p=0.000072`), `EXP-06` (`+65.13%`, `p=0.000005`), `EXP-08` (`+17.67%`, `p=0.000072`), and `EXP-11` (`+42.36%`, `p=0.000072`). `EXP-01` (stationary), `EXP-09` (`hot_single`, `-1.86%`), and `EXP-10` (short burst) are reported candidly under secondary checks.
- **Confirmatory `S1–S8` Acceptance Protocol ([`AVID_Statistical_Acceptance_Report.md`](research_tests/results/reports/AVID_Statistical_Acceptance_Report.md)):** Prospective `S1` power justification (`min N=24` for 90% SESOI power `delta=0.008`), evaluated on disjoint confirmatory trajectories **`N_conf = 48`** (`seeds >= 50001`). **`7 / 7` scientific propositions (`P1..P7`) PASS** across drift (`+27.75%`), correlated crosstalk (`+60.85%`), noisy readout (`+19.19%`), abrupt switch (`+16.89%`), periodic drift (`+28.30%`), held-out pairs (`+40.82%`), all `5` TOST equivalence controls (`|Δ|` inside `±0.0040..±0.0150`, `p=0.0000`), and `S4` identifiable parameters (`12/21` `RMSE=0.00493`, 95% CI coverage `0.958`, `Slope=1.016`, `Brier=0.05270`).
- **31.14-Min Continuous Verilator RTL Soak ([`long_horizon_soak_summary.json`](research_tests/results/json/long_horizon_soak_summary.json)):** `1868.18s`, `178 / 178` segments (`2` bridge rotations), `2,916,352` rounds, **`83,369,740` RTL cycles**, `3,152,860` bridge transactions (`0` rejects), `11,209 / 11,209` reconciled commits, bounded bridge memory (`4064 -> 4000 KB` RSS), and `79 / 79` (`0` skipped) post-soak tests.
- **V2 Collaborator Verification (`verification/sachin/roadmap/` & `V2-logs/`):** Sachin V2 suite passes `exact_model`, `selftest`, `T1`, `T2 stock`, `T3`, **`T5` (`I1..I6` all PASS**, `0/10` unflagged starving runs, `12/12` Verilator==C++, `17.0` cyc), `F10` (`N=24`, **all 24 seeds C++17 parity `< 1e-12`**, `0.06712 -> 0.05558`), `Task25`, and `recheck`, with logs and `24` 300-DPI plots archived in [`V2-logs/`](V2-logs/v2_logs_manifest.json).

### 4.3 Controller Sufficiency (`C8`, `C9`) & Dual-Timescale Hardware Integrity (`E11`, `E12`, `F4`, `F5`, `F7`)

- **Identifiability vs. Controller Sufficiency (`C8`, `C9`):** Single-window stationary $X$-syndrome inference has $\operatorname{rank}(J)=9$ ($\dim\ker(J)=12$). Stacking across non-stationary regimes lifts $\operatorname{rank}(J_{\mathrm{stack}})$ to `19` (`21 - 2`, leaving only the two stabilizer-trivial `0x0` vertical $Z$-pairs `(3,6)` and `(2,5)` under $H_X$, with `1%` effective rank `16`). In the 4-way `C9` test, unconstrained 21-D MLE yields slightly lower raw point-estimate LER (`0.06192` vs. `0.06509` for AVID V2) at the cost of severe null-space weight jitter (`2.425` nats), whereas prior-regularized Layer 3 + AVID V2 cuts epoch-to-epoch weight jitter by **`-50.4%`** (`1.202` nats; $p=0.2034$ vs. regularized Layer 3, `0.06592`).
- **Bayesian Calibration (`C3`):** Empirical posterior coverage reaches `85.1%` (nominal `90%`) and `90.1%` (nominal `95%`), reflecting mild Laplace-approximation under-dispersion near clamping bounds.
- **Deterministic RTL Latency & Zero-Stall Live Commits (`E11`, `E12`):** Across 1,500 pre/during/post live AXI4-Lite shadow-to-active weight commits, fast-loop decode latency shift is **`0.0 ns`** ($\max|\Delta t_{\mathrm{decode}}| = 0$). Cycle-derived latency at nominal `250 MHz` (`4.0 ns`/cycle) for isolated decodes with no queued input is **`88.0 ns`** (`22` AXI cycles @ $K=3$, Mode 1) and **`136.0 ns <= 300.0 ns`** worst-case (`34` cycles @ $K=5$, Mode 2, isolated decode with empty RX queue).
- **Honest Dual-Timescale Separation & Dropout Safety (`F4`, `F5`, `F7`):** Isolated `60 μs` (`60`-round) micro-bursts inside a `10 ms` slow-loop window trigger **`0` slow-loop commits** (`F4`) and are absorbed purely by the fast RTL core; sustained multi-epoch shifts achieve **`-35.36%`** adapted burst LER ($p=4.44\times 10^{-7}$) and recover within `1–2` windows (`F5`). Under **`80%` readout dropout** (`F7`), `W_min = 64` gating and the 4-state safety FSM maintain zero crashes and bounded fallback weights.
- **Simulation vs. Physical Hardware Scope:** All cycle counts and nanosecond figures are measured via cycle-accurate native Verilator SystemVerilog RTL simulation (`aa_qec_top.sv` + SVA) and QEMU ARM/ARM64 co-simulation under code-capacity/phenomenological noise; physical FPGA post-route static timing sign-off (Vivado WNS/TNS) and cryogenic QPU deployment remain future hardware steps.

### 4.4 Week 14–18 Deliverables Summary (`M2` — `AVID-DQ` `WP1–WP5`, verified at `d20b623`)

- **Archive & Zero-Skip Verification:** `152` SHA-256-indexed artifacts under [`dataset/`](dataset/README.md) ([`DATASET_MANIFEST.json`](dataset/DATASET_MANIFEST.json)), **`72 / 72` pytest passed** (`0` skipped) on Google Cloud Shell across `dataset/main/tests`, `wp1..wp5`, and `tests/avid_dq`, and **5/5** GitHub Actions CI workflows green.

| Work Package | Scope / Evaluation Set | Key Verified Metric | Primary Report |
| :--- | :--- | :--- | :--- |
| **`WP1–WP3`** (`avid-dq-v1.0.0`) | Pure Layer-1 `96` trajectories x `4,096` rounds (`393,216` canonical + `17,281,024` sustained 31m shots) | Zero truth leakage; Obs-82 LW `cond = 9,482.60`; `16/32`-state rank `9/21` vs `13/21`; Kish ESS `143.5` / Geyer ESS `1234.9` | [`AVID_DQ_FINAL_CONSOLIDATED_REPORT.md`](dataset/reports/AVID_DQ_FINAL_CONSOLIDATED_REPORT.md) |
| **`WP4`** (Google Sycamore) | `130` hardware experiments (`1,300,000` test + `325,000` train shots, `Bauxitiego/surface-code-syndromes`) | `T1` JSD `0.02983–0.07475` bits; `T2` `\|Phi\|` cosine `0.5486–0.5692`; `T4` `d=3 Z` `avid_eb` `40.247%` vs `PyMatching` `28.470%` | [`WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md`](dataset/wp4_google_external_validation/reports/WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md) |
| **`WP5`** (6-Model Ablation) | Track A: Google `d=3` `52,000` OOF shots (`104` exps); Track B: AVID-DQ `131,072` test shots & `32`-traj Q7.8 control | Track B2 **`r2d2_v2_frozen_82d`: `8.660%`** vs `8.747%` static/DQN (**`-0.99%`**, Wilcoxon `p = 1.47e-03`); Track A neural best `gnn` `39.894%` / `st_transformer` `40.002%` (ECE `0.0072`) vs `PyMatching` `28.504%` / `Correlated-Matching` `26.804%` | [`WP5_SIX_MODEL_ABLATION_REPORT.md`](dataset/wp5_six_model_ablation/reports/WP5_SIX_MODEL_ABLATION_REPORT.md) |

---

## 5. Layer 5 Standalone RTL Gate Breakdown (`200 / 200` IDs)

*(Full module-level Layer 5 RTL documentation is preserved in [`docs/traceability/LAYER5_RTL_README.md`](docs/traceability/LAYER5_RTL_README.md).)*

| Validation Set / Acceptance Gate | Scope Verified | Cases | Passed | RTL Cycles / Key Metric | Status |
| :--- | :--- | ---: | ---: | :--- | :---: |
| **Set 1** — Input, AXI4-Lite & AXI-S Ingress | `s_axis` handshakes/packing, `0x000..0x144` map, split `AW`/`W`, `WSTRB`, SLVERR, Q7.8 bounds | 44 | 44 | `2,868` RTL cycles (`Verilator 5.048 --assert`) | **PASS** |
| **Set 2** — Output & Deterministic Cycle Law | $L_{\text{core}}=2+5K$, $L_{\text{axis}}=7+5K$ (Modes `0`/`1`); $4+5K$ / $9+5K$ (Mode `2`), $\le 300\text{ ns}$ budget, OSD `{17,17,19}` @ $K=3$, `epoch_irq`, replay | 38 | 38 | `35,989` RTL cycles (`68.0 ns` core / `88.0 ns` AXI @ $K=3$) | **PASS** |
| **Set 3** — Ingress Tap & Atomic Weight Flow | `axis_ingress_tap` zero-stall drop isolation, multi-epoch swap, mid-decode `COMMIT` deferral & SLVERR lock | 36 | 36 | `17,000` RTL cycles (`0` fast-path stall cycles) | **PASS** |
| **Set 4** — Backpressure, Reset & 10k Stress | Mid-decode `aresetn` across all BP states, 16-deep FIFO full/drain, 10,000-syndrome stress, VCD/SHA-256 | 40 | 40 | `384,457` RTL cycles (`10,000` stream + `1,576` M1 TB) | **PASS** |
| **Set 5** — Q7.8 Min-Sum, OSD-0, SVA & XDC | 3,840-state golden Q7.8 sweep, `wx != wz` tie-break, GF(2) parity, bound SVA firing, `4.000 ns` XDC | 42 | 42 | `175,631` RTL cycles (`0 / 3,840` golden mismatches) | **PASS** |
| **Layer 5 Total (`G1`–`G8`)** | **Complete 5-Set Canonical Suite, Standalone M1 TB & All 8 Gates** | **200 IDs** | **200 IDs** | **`617,521` native Verilator RTL cycles (`0` failures)** | **PASS** |

![Group E RTL Correctness & Dual-Loop Isolation](research_tests/results/plots/fig04_groupE_rtl_correctness_and_dualloop_isolation.png)
