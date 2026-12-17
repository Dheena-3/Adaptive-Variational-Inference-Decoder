# AVID Dataset & AVID-DQ Statistical Qualification Archive

- **Dataset Version:** `avid-dq-v1.0.0`
- **Source Git Commit:** `bfa494e86fde44a81d21183f6fa10f4be3c8f809`
- **Primary Reproduction Command:** `python3 scripts/run_avid_dq_pipeline.py --require-clean` (or `bash run_scripts/run_avid_dq.sh`)

## Directory Layout
- `main/` — Longer-duration `48`-trajectory (`4,096` rounds each = `196,608` shots) syndrome-to-correction dataset with physically separated ordinary inference inputs (`avid_dq_inputs_shots.csv`, `avid_dq_epochs_inputs.jsonl`) and simulator truth targets (`avid_dq_truth_targets.csv`, `avid_dq_true_theta_epochs.jsonl`), `dataset_sha256.json`, and `main/tests/`.
- `wp1_covariance/` — WP1 structural profile, `COV-01..10`, X/Z dependency, `TMP-01..07`, 21-D parameter covariance, `results/`, `plots/`, `logs/`, and `tests/`.
- `wp2_benchmarking/` — WP2 integrity `DQ-01..10`, 4-scenario benchmarks, `DB-01..08`, `LAB-01..08`, rare-event CIs, `results/`, `plots/`, `logs/`, and `tests/`.
- `wp3_complexity/` — WP3 hierarchical variance/ICC, structural & Raue profile-likelihood identifiability, DoF, Kish vs Geyer ESS, separated CV strategies, power, and neutral evidence matrix, `results/`, `plots/`, `logs/`, and `tests/`.
- `reports/` — [AVID_DQ_Protocol_and_References.md](reports/AVID_DQ_Protocol_and_References.md) (with academic references R1-R26) and [AVID_DQ_Statistical_Evidence_Report.md](reports/AVID_DQ_Statistical_Evidence_Report.md).
