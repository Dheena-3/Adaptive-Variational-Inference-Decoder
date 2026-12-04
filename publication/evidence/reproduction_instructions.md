# Clean-Checkout Reproduction Instructions

1. Clone branch `AVID_EPJ_Patches`:

```bash
git clone -b AVID_EPJ_Patches https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder.git
cd Adaptive-Variational-Inference-Decoder
```

2. Run the single-command clean publication gate (add `--long-horizon` to include the 31-minute continuous Verilator RTL + C++ `avid_daemon` soak alongside repo/provenance validators, C++/Verilator/QEMU builds, baseline tests, controlled scientific campaign `EXP-01..EXP-11`, read-only statistical analysis, publication figures/reports, and modular `research_tests` `00_..15_`):

```bash
bash run_publication_gate.sh --clean --require-clean-git --long-horizon
```

3. Re-run only read-only statistical analysis over archived raw trials (guaranteed zero mutation of raw records):

```bash
python3 research_tests/09_scientific_experiments/statistical_analysis/analyse_campaign.py \
    --input research_tests/results/raw/scientific_campaign_trials.jsonl \
    --output research_tests/results/processed/
```
