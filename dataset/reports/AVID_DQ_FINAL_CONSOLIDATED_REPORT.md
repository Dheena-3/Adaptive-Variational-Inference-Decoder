# AVID-DQ Final Consolidated Statistical Qualification Report

- **Dataset Version:** `avid-dq-v1.0.0` (`layer1_canonical_stimulus_only`)
- **Source Git Commit:** `861a84881c3115a3256c075b4849d86b733557cf`
- **Sample Dimensions:** `96` trajectories (`{'train': 196608, 'val': 65536, 'test': 131072}`) = `393216` shots (`1536` epochs)

---

## 1. WP1 — Structural Profile & Statistical Covariance
- **Binary Syndrome (`8-D`):** max off-diagonal `|phi| = 0.2143`, max discrete MI `= 0.01498` nats, sample `cond = 7.41`, max VIF `= 1.0875`.
- **Epoch Feature Matrix (`82-D`):** sample `cond = 1.15e+15`, Ledoit-Wolf shrinkage `rho = 0.0039` -> `cond = 9482.60` ([R1]).
- **Causal Caveat:** Cross-basis `X/Z` phi/MI reflects shared temporal/readout gating and does not prove physical `X/Z` qubit crosstalk.
- **WP1 Report:** [WP1_REPORT.md](../wp1_covariance/WP1_REPORT.md)

---

## 2. WP2 — Dataset Integrity, Distributional Similarity & Logical Ambiguity
- **Integrity (`DQ-01..10`):** Zero leakage=`True`, 100% syndrome order=`True`, 100% stabilizer equivalence=`True`, seed reproducibility=`True`, zero overlaps=`True`.

| Scenario | Traj | Shots | `H(S)` | `H(L)` | `H(L\|S)` | Static LER | Bayes Floor | Ambig Frac |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stationary` | 24 | 98304 | 1.0440 | 0.2688 | 0.0900 | 3.152% | 2.529% | 9.47% |
| `correlated` | 24 | 98304 | 1.8153 | 0.4181 | 0.1870 | 7.489% | 4.028% | 8.16% |
| `burst` | 24 | 98304 | 1.2516 | 0.3234 | 0.1205 | 4.189% | 2.792% | 9.33% |
| `drifting` | 24 | 98304 | 1.3965 | 0.3565 | 0.1390 | 4.818% | 3.193% | 9.85% |

- **WP2 Report:** [WP2_REPORT.md](../wp2_benchmarking/WP2_REPORT.md)

---

## 3. WP3 — Variance Decomposition, Identifiability, DoF & Complexity Constraints
- **Hierarchical ICC ([R19]):** Epoch `ICC(1) = 0.6469`, Shot `ICC(1) = 0.01254`.
- **Separated ESS ([R25], [R26]):** Epoch Kish clustering ESS `= 143.5` vs Geyer autocorrelation ESS `= 1234.9`.
- **Identifiability ([R15], [R16]):** `16-state` rank `= 9/21`, `32-state` rank `= 13/21`, unregularized FIM `cond = 7.37e+16` -> regularized `cond = 1474.09`.
- **Separated CV ([R20], [R21], [R22]):** Grouped RMSE `= 0.01392`, Nested RMSE `= 0.01415`, LOSO max RMSE `= 0.02664`.
- **WP3 Report & Evidence Matrix:** [WP3_REPORT.md](../wp3_complexity/WP3_REPORT.md) | [AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md](AVID_DQ_STATISTICAL_EVIDENCE_MATRIX.md)
