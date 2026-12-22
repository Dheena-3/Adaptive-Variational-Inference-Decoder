# AVID V2 Release Freeze Memo — `AVID_UNIFIED_RC_2026-12-18` (`M2`)

## 1. Milestone Map (Clarifying `M1` vs `M2`)

| GitHub Milestone | Dates | Release Tag | Scope |
| :--- | :--- | :--- | :--- |
| **`M1: Dec 5–11 Integration & Freeze`** | Dec 5–11, 2026 | `AVID_UNIFIED_RC_2026-12-11` (`dbe08b9`) | 5-layer C++/RTL/QEMU integration, `G2` sidecar scoring & Layer-1 4-mode replay, `G3` calibration rules, `G4` 64-entry causal queue, `G5` dual clean-clone proof, 13-stage gate & 31.14m RTL soak (Issues `#23`–`#28`). |
| **`M2: Dec 14–18 Dataset, ML & Handover`** | Dec 14–18, 2026 | `AVID_UNIFIED_RC_2026-12-18` | Pure Layer-1 `avid-dq-v1.0.0` dataset (`96` trajectories / `393,216` canonical + `17,281,024` sustained shots), `WP1–WP3` statistical qualification, `WP4` Google Sycamore external validation (`1.3M` shots), `WP5` 6-model ablation (`4` supervised + `2` RL), README sync, and RC handover package (Issues `#31`–`#33`). |

## 2. `M2` (Dec 14–18) Closure Matrix

| Day | Deliverable | Resolution & Evidence | Status |
| :--- | :--- | :--- | :---: |
| Mon 14 Dec | Canonical repo, revision, 82-D R2D2 V2 runtime & 5-layer interfaces | `AVID_EPJ_Patches`, `checkpoints/v2/r2d2_v2_trained.bin` (`4ac023567ee12819...`), `docs/traceability/LAYER1..LAYER5_*.md` | PASS |
| Tue 15 Dec | Calibration rules (`veto`, `hybrid_a`, `hybrid_ab`) integrated into estimator & RTL | `fc86389` / `d09df11` (`avid_daemon.cpp`, `noise_model.cpp`, `lbfgs_optimizer.h`) | PASS |
| Wed 16 Dec | Pure Layer-1 `avid-dq-v1.0.0` dataset with separated inputs/truth + `WP1–WP3` | `861a848` / `052c9c9` (Issue `#32`, `57/57` GCS pass, `datasets/avid_dq_v1/`, `dataset/main/`) | PASS |
| Thu 17 Dec | Reproducible ML/RL training & benchmark (`WP4` Google Sycamore + `WP5` 6-model ablation) | `c72ad81` (`WP4`, `10/10` pass) & `d20b623` (`WP5`, `72/72` GCS zero-skip pass; `r2d2_v2_frozen_82d` `8.660%` vs `8.747%` static, Wilcoxon `p = 1.47e-03`) | PASS |
| Fri 18 Dec | Sync root `README.md`, package `release/AVID_UNIFIED_RC_2026-12-18/`, verify 5/5 CI & tag | Issue `#33` (`scripts/package_unified_rc.py`, `RELEASE_MANIFEST.json`, `RESULTS/manifest.csv`) | PASS |

## 3. Collaborator PRs & Post-Tag Week 3 Handover Status

> **Tag immutability note:** The original annotated tag `AVID_UNIFIED_RC_2026-12-18` remains **untouched** at `23e2734` (`frozen_code_commit: a832073`). Post-tag merges and Week 3 audit fixes landed sequentially on `AVID_EPJ_Patches`:

- **PR `#29` (`chasinrukup:sachin-rc-2026-12-11-independent-run`):** **MERGED** (`5d0e9f0`, review fixes `7142d1c`).
- **PR `#30` (`Dheena-3:dhaya-week-14-18`):** **MERGED** (`fcbe151`, `Hx`/`Hz` fix `92c7718`).
- **V3 Revision & CI Fixes (`bd00467`..`a40941f`):** `pytest>=8.0.0` Dockerfile pin (`bd00467`), `S4` `1e-6` leverage tolerance (`ef97088`), `T5` `I2`/`I5` label narrowing (`6952e68`), `d=5` 25-qubit scan (`bc5a36b`), `--project-pairs` switch & 180-trial Mode B vs D ablation (`04f5283`, `5fb309c`), consolidated V3 report (`b09534c`, `a40941f`), and zero-skip Verilator bridge lookup (`aac3c11`, 5/5 CI green).
- **Week 3 Handover (`HANDOVER_WEEK3/`):** Principal matched decoder comparison (`run_scripts/run_m2_principal_comparison.sh`), matched single/pair calibration-to-correction trace (`HANDOVER_WEEK3/calibration_trace/`), and reconciled calibration claims + calibrated-vs-uncalibrated `avid_r2d2` regression (`HANDOVER_WEEK3/CALIBRATION_CLAIMS_RECONCILIATION.md`).
- **Still external / pending outside this patch set:** Reconciliation of Ranjini's reported `84`-trajectory / `344,064`-record dataset against `avid-dq-v1.0.0` (`96` trajectories / `393,216` shots) and archival source identification for the external `"Task 17"` label.

## 4. Mandatory Simulation-Only & Hardware Boundary

All RTL cycle/latency measurements (`17` core / `22` AXI cycles @ `K=3`, nominal `250 MHz`) come from native Verilator (`--assert`) simulation and QEMU user-mode ARM/ARM64 tests at `d=3`. `WP4`/`WP5` evaluate public Google Sycamore experimental shots (`Bauxitiego/surface-code-syndromes`) without `.dem` hypergraphs or physical qubit pins, and `tensor_network` coverage in HuggingFace `test.parquet` is `0.0%` (`0/52,000`). No physical FPGA board timing closure or cryogenic QPU hardware execution is claimed.
