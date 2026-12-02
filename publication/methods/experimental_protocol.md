# Experimental Protocol & Matched Comparison Rules

1. **Frozen Design Matrix:** All experiments (`EXP-01..EXP-11`) are specified in `research_tests/configs/experiment_matrix.yaml` with canonical SHA-256 configuration hashing recorded in per-experiment and final run manifests.
2. **Matched Stimulus Enforcement:** For each independent trajectory (`trajectory_id`), canonical stimuli are generated once and fed cleanly (without latent truth labels) to each arm (`C0_static`, `C1_adaptive_v2`, `C2_calibrated_v2`, and ablation arms).
3. **Immutable Raw Recording:** Trial-level counts (`shot_count`, `logical_failures`, `ler`), stimulus SHA-256, exact consumed event-ID digest, and checkpoint/config SHA-256 are appended to `research_tests/results/raw/scientific_campaign_trials.jsonl`.
4. **Read-Only Post-Hoc Analysis:** `research_tests/09_scientific_experiments/statistical_analysis/analyse_campaign.py` computes processed tables, CIs, hypothesis tests, and plots strictly read-only from archived raw files without regenerating or mutating raw records.
5. **Live Bridge Isolation (`EXP-07`):** Nominal binary-stream and burst-stress controller/bridge sessions each launch an isolated `avid_cosim_bridge` instance so RTL active-bank epoch state starts cleanly at zero and every request/acknowledgement is traced and reconciled.
