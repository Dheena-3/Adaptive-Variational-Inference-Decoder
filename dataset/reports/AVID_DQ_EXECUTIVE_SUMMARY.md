# AVID-DQ Executive Summary

- **Dataset Version:** `avid-dq-v1.0.0` (`layer1_canonical_stimulus_only`)
- **Source Git SHA:** `082cf42eb2cafc660a2248134601e8080e39916f` | **Execution Environment:** `gcs_cloud_shell`
- **Dataset Size:** `96` independent trajectories x `4096` QEC rounds = `393216` shot records (`1536` epoch windows)
- **Legacy Reconciliation:** `datasets/avid_dq_v1` (`96` trajectories) is strictly separate from legacy `datasets/seven_stage_v1` (`13` trajectories).
- **Data Integrity (`DQ-01..10`):** Zero ground-truth leakage=`True`, 100% syndrome ordering=`True`, 100% stabilizer equivalence=`True`, seed reproducibility=`True`, zero partition overlap=`True`.
- **Conditioning & Rank:** Obs-82 sample condition number `1.15e+15` -> Ledoit-Wolf shrinkage (`rho=0.0039`) reduces `cond` to `9482.60`; Obs-82 effective rank `r_eff=20.18` / `PR=12.28`.
- **Separated ESS & Power:** Kish clustering ESS `= 143.5` epochs; Geyer autocorrelation ESS `= 1234.9` epochs; Cohen overall MDE (`90%` power) `= 1.2145%`.
- **Identifiability Boundary:** 16-state structural rank `9/21` vs 32-state calibration rank `13/21`.
