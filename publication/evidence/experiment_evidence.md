# Experimental Evidence Summary

- **Experiments (`EXP-01` .. `EXP-11`):** Executed cleanly under frozen design `research_tests/configs/experiment_matrix.yaml` with full provenance manifests in `research_tests/results/raw/experiment_manifests/` and `research_tests/results/manifests/final_run_manifest.json`.
- **Immutable Raw Data:** `research_tests/results/raw/scientific_campaign_trials.jsonl` archives every matched trajectory record with consumed event hashes and checkpoint/config SHA-256 digests.
- **Statistical Report & Tables:** Generated read-only by `research_tests/09_scientific_experiments/statistical_analysis/analyse_campaign.py` into `research_tests/results/processed/`, `research_tests/results/tables/campaign_statistical_table.csv`, and `research_tests/results/reports/AVID_Statistical_Report.md`.
