# AVID_UNIFIED_RC_2026-12-11 Package Map

This directory mirrors the Section F unified release layout without duplicating tracked repository sources:

- `README_FIRST.md` — Install, smoke check, full 13-stage gate, 31-min RTL soak, and G5 dual clean-clone reproduction commands.
- `FREEZE_MEMO.md` — Gate G1–G7 acceptance summary and simulation-only boundary.
- `MANUSCRIPT/intro_related_work.md` — Introduction, dual-timescale architecture, alias calibration, and related work text.
- `RELEASE_MANIFEST.json` — Frozen `C_code` / `C_results` commits, checkpoint SHA-256, toolchains, and verified gate summaries.
- `RESULTS/manifest.csv` — SHA-256 index across regenerated campaign, protocol, soak, G5 reproduction, waveform, and figure artifacts.

## Repository Source Mapping

- `SOURCE/` -> `software/`, `firmware/`, `deployment/`, `simulation/`, `architecture/`
- `TESTS/` -> `tests/`, `simulation/tests/`, `research_tests/`, `verification/sachin/roadmap/pipeline_tests/`
- `RUNS/` -> `V2-logs/`, `research_tests/logs/`
- `MATH/` -> `mathematical_model/`
- `CALIBRATION/` -> `docs/calibration/`, `software/src/inference/noise_model.{h,cpp}`, `software/src/estimator/lbfgs_solver.{h,cpp}`
