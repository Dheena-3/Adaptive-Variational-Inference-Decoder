# AVID Research, Statistical Validation & Publication Test Suite (`research_tests/`)

Reproducible validation, statistical analysis, failure-injection, and research-readiness suite built on `AVID_EPJ_Patches`.

## Directory Layout

- `common/`: Shared statistical, bootstrap, multiple-testing, stimulus-matching, provenance, and reporting helpers (`stats_utils.py`, `paired_trials.py`, `cluster_bootstrap.py`, `confidence_intervals.py`, `multiple_testing.py`, `provenance.py`, `stimulus_integrity.py`, `statistical_report.py`).
- `configs/`: Frozen `experiment_matrix.yaml`, `hypothesis_families.yaml`, and `statistical_policy.yaml`.
- `schemas/`: JSON Schemas for stream events, observations, posteriors, calibration, commits, manifests, trial records, statistical outputs, and provenance.
- `00_contracts/` .. `08_end_to_end/`: Layer 1–5 bridge, 82-D V2 runtime, estimation, calibration interface, atomic commit, HW/SW bridge ordering, RTL safety, and matched end-to-end tests.
- `09_scientific_experiments/`: Campaign execution (`run_scientific_campaign.py`) covering `EXP-01..EXP-11` plus independent read-only statistical analysis under `statistical_analysis/`.
- `10_statistical_validation/` .. `13_publication_evidence/`: Trajectory-level inferential statistics checks, separated latency/memory audits, provenance/hash matching checks, and `claims.yaml` consistency checks.
- `14_failure_injection/`: Commit ack loss, burst/delayed reconciliation, duplicate/out-of-order tx rejection, stale update rejection, timeout fallback, and mid-run reset recovery tests.
- `15_research_readiness/`: Manifest completeness, immutable raw trial archival, claim-to-evidence links, figure/table regeneration, and explicit limitations checks.

## Canonical Workflows

Run full 13-stage clean publication gate:

```bash
bash run_publication_gate.sh --clean
```

Run read-only statistical analysis over archived raw trials (never modifies `results/raw/`):

```bash
python3 research_tests/09_scientific_experiments/statistical_analysis/analyse_campaign.py \
    --input research_tests/results/raw/scientific_campaign_trials.jsonl \
    --output research_tests/results/processed/
```
