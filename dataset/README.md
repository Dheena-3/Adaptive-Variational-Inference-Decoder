# AVID Dataset & AVID-DQ Statistical Qualification Archive

- **Dataset Version:** `avid-dq-v1.0.0` (`layer1_canonical_stimulus_only`)
- **Source Git Commit:** `861a84881c3115a3256c075b4849d86b733557cf`
- **GCS Reproduction Command:** `bash scripts/run_avid_dq_gcs.sh`

## Directory Layout
- `main/` — `96`-trajectory (`393216`-shot) pure Layer-1 dataset with physical separation between inference inputs and ground truth, `dataset_sha256.json`, and `main/tests/` (`5` test suites).
- `wp1_covariance/` — WP1 `COV-01..10`, X/Z dependency, `TMP-01..07`, 21-D parameter covariance, `WP1_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`9` test suites).
- `wp2_benchmarking/` — WP2 integrity `DQ-01..10`, `DB-01..08`, `LAB-01..08`, rare-event CIs, power & ESS, `WP2_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`11` test suites).
- `wp3_complexity/` — WP3 hierarchical variance/ICC, FIM + Raue profile likelihood, DoF, Kish vs Geyer ESS, separated CV, learning curves, `WP3_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`13` test suites).
- `wp4_google_external_validation/` — WP4 external validation against Google Sycamore (`Bauxitiego/surface-code-syndromes`, `130` experiments, `1.3M` test shots) across `T1..T5`, `WP4_GOOGLE_EXTERNAL_VALIDATION_REPORT.md`, `WP4_FEATURE_MAPPING_AND_EXECUTABILITY.md`, `configs/`, `results/`, `plots/`, `logs/`, and `tests/` (`5` test suites).
- `wp5_six_model_ablation/` — WP5 frozen six-model ablation (`MLP`, `LSTM`, `ST-Transformer`, `GNN`, `DQN`, `R2D2` + baselines) across Google `d=3` 2-fold center-grouped (`52k` OOF shots across `104` exps) and AVID-DQ (`131k` test shots & `32`-trajectory closed-loop Q7.8 control), `reports/`, `results/`, `plots/`, `logs/`, and `tests/` (`4` test suites).
- `reports/` — `AVID_DQ_FINAL_CONSOLIDATED_REPORT.md`, `AVID_DQ_EXECUTIVE_SUMMARY.md`, `AVID_DQ_PROTOCOL_AND_CORRECTIONS.md`, `AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md`.
- `manifests/` — `DATASET_MANIFEST.json`, `PROVENANCE_MANIFEST.json`, `SHA256SUMS.txt`, `TEST_EXECUTION_MANIFEST.json`.
