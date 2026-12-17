# AVID Dataset & AVID-DQ Statistical Qualification Archive

- **Dataset Version:** `avid-dq-v1.0.0` (`layer1_canonical_stimulus_only`)
- **Source Git Commit:** `082cf42eb2cafc660a2248134601e8080e39916f`
- **GCS Reproduction Command:** `bash scripts/run_avid_dq_gcs.sh`

## Directory Layout
- `main/` — `96`-trajectory (`393216`-shot) pure Layer-1 dataset with physical separation between inference inputs and ground truth, `dataset_sha256.json`, and `main/tests/` (`5` test suites).
- `wp1_covariance/` — WP1 `COV-01..10`, X/Z dependency, `TMP-01..07`, 21-D parameter covariance, `WP1_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`9` test suites).
- `wp2_benchmarking/` — WP2 integrity `DQ-01..10`, `DB-01..08`, `LAB-01..08`, rare-event CIs, power & ESS, `WP2_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`11` test suites).
- `wp3_complexity/` — WP3 hierarchical variance/ICC, FIM + Raue profile likelihood, DoF, Kish vs Geyer ESS, separated CV, learning curves, `WP3_REPORT.md`, `results/`, `plots/`, `logs/`, and `tests/` (`13` test suites).
- `reports/` — `AVID_DQ_FINAL_CONSOLIDATED_REPORT.md`, `AVID_DQ_EXECUTIVE_SUMMARY.md`, `AVID_DQ_PROTOCOL_AND_CORRECTIONS.md`, `AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md`.
- `manifests/` — `DATASET_MANIFEST.json`, `PROVENANCE_MANIFEST.json`, `SHA256SUMS.txt`, `TEST_EXECUTION_MANIFEST.json`.
