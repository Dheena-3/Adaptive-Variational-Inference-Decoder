# WP2 Report: Dataset Integrity, Distributional Benchmarking & Logical Ambiguity

- **Dataset Version:** `avid-dq-v1.0.0` | **Git Commit:** `082cf42eb2cafc660a2248134601e8080e39916f`
- **Integrity (`DQ-01..10`):** Zero ground-truth leakage=`True`, 100% syndrome ordering=`True`, 100% stabilizer correction equivalence=`True`, seed reproducibility=`True`, zero train/val/test overlaps=`True`.
- **Separated ESS ([R25], [R26]):** Shot Kish clustering ESS=`7512.3` (`DEFF=52.34`) vs Geyer autocorrelation ESS=`353506.7`.
- **Trajectory Power (`N=96`, `24`/scenario [R24]):** Per-scenario MDE (80% power) = `1.0186%`, overall MDE (90% power) = `0.5893%`.

## Generated Artifacts
- Tables: `results/integrity_audit.json`, `distributional_similarity.csv`, `regime_transition_metrics.csv`, `label_ambiguity_summary.csv`, `posterior_ambiguity_curve.csv`, `bayes_error_floor.csv`, `coverage_and_calibration.csv`, `power_and_ess_summary.json`
- Plots: 6 high-resolution (`300 DPI`) PNG figures in `plots/`
