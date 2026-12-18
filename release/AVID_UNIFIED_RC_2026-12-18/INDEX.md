# AVID_UNIFIED_RC_2026-12-18 Package Map (`M2`)

This directory packages the **Milestone `M2` (Dec 14–18, 2026)** release candidate alongside prior **`M1` (`AVID_UNIFIED_RC_2026-12-11`)** provenance without duplicating tracked sources:

- `README_FIRST.md` — Principal `M1` 13-stage gate and `M2` GCS (`AVID-DQ`, `WP4`, `WP5`) reproduction commands.
- `FREEZE_MEMO.md` — `M1` vs `M2` milestone map, Dec 14–18 closure matrix, open collaborator PR notes (`#29`, `#30`), and hardware boundary.
- `RELEASE_MANIFEST.json` — Frozen `C_code` / `C_results` commits, checkpoint SHA-256, toolchains, and `M1` + `M2` summaries.
- `RESULTS/manifest.csv` — SHA-256 inventory across `research_tests/results/`, `V2-logs/`, `checkpoints/v2/`, `configs/avid_dq/`, `training/configs/`, `datasets/avid_dq_v1/`, and `dataset/` (`main`, `wp1..wp5`, `reports`, `manifests`).

## Repository Source Mapping

- `SOURCE/` -> `software/`, `firmware/`, `deployment/`, `simulation/`, `architecture/`
- `TRAINING & CHECKPOINTS/` -> `training/`, `checkpoints/v2/`
- `DATASETS & QUALIFICATION/` -> `datasets/avid_dq_v1/`, `dataset/` (`main`, `wp1_covariance`, `wp2_benchmarking`, `wp3_complexity`, `wp4_google_external_validation`, `wp5_six_model_ablation`, `reports`, `manifests`)
- `TESTS & RUNNERS/` -> `tests/`, `simulation/tests/`, `research_tests/`, `run_scripts/`, `scripts/avid_dq/`
- `CALIBRATION/` -> `docs/calibration/`, `software/src/inference/noise_model.{h,cpp}`, `software/src/inference/lbfgs_optimizer.h`
