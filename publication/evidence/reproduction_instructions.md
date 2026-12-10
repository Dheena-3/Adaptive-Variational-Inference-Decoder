# Clean-Checkout Reproduction Instructions

1. Clone branch `AVID_EPJ_Patches`:

```bash
git clone -b AVID_EPJ_Patches https://github.com/Teraformer09/Adaptive-Variational-Inference-Decoder.git
cd Adaptive-Variational-Inference-Decoder
```

2. Ensure required toolchain dependencies (`verilator`, `cmake`, `g++`, `g++-arm-linux-gnueabihf`, `g++-aarch64-linux-gnu`, `qemu-user`, `qemu-user-static`) are installed, then run the single-command clean publication gate (enforces `AVID_REQUIRE_NATIVE_VERILATOR=1`, `AVID_REQUIRE_ARM_GUEST=1`, zero skipped tests across `simulation/tests/` + `tests/` + `research_tests/`, and optionally the 31-minute Verilator RTL + C++ `avid_daemon` soak with `--long-horizon`):

```bash
bash run_publication_gate.sh --clean --require-clean-git --long-horizon
```

3. Re-run only read-only statistical analysis over archived raw trials (guaranteed zero mutation of raw records):

```bash
python3 research_tests/09_scientific_experiments/statistical_analysis/analyse_campaign.py \
    --input research_tests/results/raw/scientific_campaign_trials.jsonl \
    --output research_tests/results/processed/
```
