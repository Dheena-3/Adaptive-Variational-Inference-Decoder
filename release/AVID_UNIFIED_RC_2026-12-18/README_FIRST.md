# AVID_UNIFIED_RC_2026-12-18 — Reproduction & Handover Guide (`M2`)

## Overview

`AVID_UNIFIED_RC_2026-12-18` is the **Milestone `M2` (Dec 14–18, 2026)** release candidate on `AVID_EPJ_Patches`, building directly atop **`M1` (`AVID_UNIFIED_RC_2026-12-11`, `dbe08b9`)** by adding:
- Pure Layer-1 `avid-dq-v1.0.0` syndrome-to-correction dataset (`96` trajectories x `4,096` rounds = `393,216` canonical + `17,281,024` sustained 31m shots) with separated inputs and truth targets (`datasets/avid_dq_v1/`, `dataset/main/`).
- `WP1–WP3` statistical qualification reports, 300-DPI plots, and SHA-256 manifests (`dataset/wp1_covariance/`, `wp2_benchmarking/`, `wp3_complexity/`, `dataset/reports/`).
- `WP4` external validation against Google Sycamore `Bauxitiego/surface-code-syndromes` (`130` experiments, `1.3M` test shots).
- `WP5` frozen 6-model ablation (`MLP`, `LSTM`, `ST-Transformer`, `GNN`, `DQN`, `R2D2` + `r2d2_v2_frozen_82d` + non-neural baselines) across Google `d=3` (`52,000` OOF shots) and AVID-DQ (`131,072` test shots & `32`-trajectory closed-loop Q7.8 control).

See `INDEX.md` for the complete file map and `FREEZE_MEMO.md` for `M1` + `M2` closure status and open collaborator PR notes.

## Environment Requirements

- Linux x86_64 (or Google Cloud Shell), GCC/G++ (`>= 12`), CMake (`>= 3.16`), GNU Make
- Native Verilator (`>= 5.020`, `--assert`), ARM/ARM64 cross-compilers, `qemu-user`
- Python `>= 3.10` with `dependencies/requirements.txt` (`numpy`, `scipy`, `pyyaml`, `pytest`, `matplotlib`, `scikit-learn`); `WP4`/`WP5` additionally install `pyarrow`, `huggingface_hub`, and CPU `torch` on Cloud Shell.
- Determinism settings: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=2026`

## 1. Principal Single-Command Matched Decoder Comparison (Week 3 Handover for Sachin)

Freeze against branch `AVID_EPJ_Patches` (**Week 3 handover commit recorded in `HANDOVER_WEEK3/principal_comparison/sha256_manifest.json`**; original annotated tag `AVID_UNIFIED_RC_2026-12-18` stays untouched at `23e2734`). Run all three principal decoders (`static`, `joint_dp_proj`, frozen 82-D `avid_r2d2`) on the identical M2 test subset with **one command**:

```bash
bash run_scripts/run_m2_principal_comparison.sh
```

Add `--include-calibrated` to append `N=256` `veto`, `hybrid_a`, and `hybrid_ab` variants (paired bootstrap 95% CIs + SHA-256 manifest written to `HANDOVER_WEEK3/principal_comparison/`).

## 2. Full-System Reproduction (`M1`: 13-Stage RTL/QEMU Gate & Soak)

```bash
bash run_publication_gate.sh --clean --require-clean-git --soak-seconds 0
bash run_scripts/run_long_soak_31m.sh
```

## 3. Week 14–18 Dataset, External Validation & 6-Model Ablation (`M2` on GCS)

```bash
# Pure Layer-1 AVID-DQ collection (31m GCS run) + WP1-WP3 + zero-skip pytest
bash run_scripts/run_avid_dq.sh

# WP4 external validation against Google Sycamore (T1-T5)
bash run_scripts/run_wp4_google_validation.sh

# WP5 frozen 6-model ablation (4 supervised + 2 RL + non-neural baselines)
bash run_scripts/run_wp5_six_model_ablation.sh
```

## 4. Release Manifest Regeneration & Integrity Check

```bash
python3 scripts/package_unified_rc.py \
  --release-tag AVID_UNIFIED_RC_2026-12-18 \
  --code-commit <C_CODE_SHA> \
  --results-commit <C_RESULTS_SHA>
python3 tools/validate_repository.py
python3 tools/verify_provenance.py
```

## Expected Release Artifacts

- `RELEASE_MANIFEST.json`: Exact `C_code` / `C_results` SHAs, milestone metadata, R2D2 V2 checkpoint SHA-256 (`4ac023567ee12819...`), and `M1` + `M2` dataset/WP4/WP5 summaries.
- `RESULTS/manifest.csv`: SHA-256 inventory of `research_tests/results/`, `V2-logs/`, `checkpoints/v2/`, `configs/avid_dq/`, `training/configs/`, `datasets/avid_dq_v1/`, and `dataset/` (`main`, `wp1..wp5`, `reports`, `manifests`).
