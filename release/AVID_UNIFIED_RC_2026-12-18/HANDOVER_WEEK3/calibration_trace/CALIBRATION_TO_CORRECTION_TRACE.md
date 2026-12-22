# Calibration-to-Correction Trace — Frozen M2 (Matched Single vs Hot Pair)

- **Git HEAD:** `a40941fde96eedadd2524625e9d9f4690bbe33eb` (original RC tag `AVID_UNIFIED_RC_2026-12-18` @ `23e2734572579b4405a51c9725fd0d6c34dede72`)
- **Simulator Mode:** `cpp_cycle_exact_reference_fallback`
- **Parameters:** `seed=124815`, `cal_seed=100124815`, `rounds=4096`, `window=256`, `commit_delay=0`, `s_x=0x04` (`Z_3` `0x008` vs `Z_4 Z_5` `0x030`)
- **Runtime Record Path:** `avid_daemon.cpp:1226-1297` (`lab_sl[16][2]`, `wilson_ci95` -> `g_model_z.pair_rule_veto_mask_`) -> `avid_daemon.cpp:1763-1765` (`fit_hybrid_histogram` vs `fit_histogram`) -> `noise_model.cpp:621` (veto check during pair projection) -> `avid_daemon.cpp:1922-1999` (`avid_fallback_step` -> `sachin_sched` -> `avid_hal_write_weights_and_commit`) -> `metrics.json['calibration']`. Note: Layer 3 Python `CalibrationRecord` (`layer3/inference/calibration.py`) is a separate Python contract and is **not** serialized directly by `avid_daemon`.

| Scenario | Mode | Rule | N | `g=4` `[l=0,l=1]` | Veto `0x04` | `θ(Z3)` / `θ(Z4Z5)` | Base Q7.8 `[Z3,Z4,Z5]` | Final Q7.8 `[Z3,Z4,Z5]` | Edits (ep/tot) | `hw_ep` / Cksum After | `s_x=0x04` Decision | LER vs Static (%) |
| :--- | :--- | :--- | ---: | :--- | :---: | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `alias_single_hot_matched` | `avid_r2d2` | `off` | 0 | — | no | `0.0203` / `0.0739` | `[849, 377, 546]` | `[849, 203, 225]` | 2/44 | `15` / `0x45F97D58` | `Z4Z5` (`0x030`) | 9.595 vs 3.223 (+6.372 pp) |
| `alias_single_hot_matched` | `avid_r2d2` | `veto` | 256 | [3, 26] | YES | `0.0203` / `0.0739` | `[849, 377, 546]` | `[849, 377, 546]` | 0/3 | `15` / `0xBB3763E2` | `Z3` (`0x008`) | 7.764 vs 3.223 (+4.541 pp) |
| `alias_single_hot_matched` | `avid_r2d2` | `hybrid_a` | 256 | [3, 26] | mask-off | `0.0537` / `0.0146` | `[592, 503, 986]` | `[807, 333, 455]` | 4/24 | `14` / `0xFB24846C` | `Z4Z5` (`0x030`) | 7.104 vs 3.223 (+3.881 pp) |
| `alias_single_hot_matched` | `avid_r2d2` | `hybrid_ab` | 256 | [3, 26] | YES | `0.0537` / `0.0146` | `[592, 503, 986]` | `[592, 503, 986]` | 0/0 | `14` / `0x102E1D4E` | `Z3` (`0x008`) | 3.223 vs 3.223 (+0.000 pp) |
| `alias_single_hot_matched` | `joint_dp_proj` | `hybrid_ab` | 256 | [3, 26] | YES | `0.0542` / `0.0065` | `[684, 628, 944]` | `[684, 628, 944]` | 0/0 | `14` / `0xE67C4B6D` | `Z3` (`0x008`) | 3.223 vs 3.223 (+0.000 pp) |
| `correlated_noise` | `avid_r2d2` | `off` | 0 | — | no | `0.0176` / `0.0756` | `[955, 392, 533]` | `[955, 179, 198]` | 2/51 | `16` / `0x264BEBC8` | `Z4Z5` (`0x030`) | 4.712 vs 9.448 (-4.736 pp) |
| `correlated_noise` | `avid_r2d2` | `veto` | 256 | [19, 5] | no | `0.0176` / `0.0756` | `[955, 392, 533]` | `[955, 179, 198]` | 2/44 | `16` / `0x264BEBC8` | `Z4Z5` (`0x030`) | 4.688 vs 9.448 (-4.760 pp) |
| `correlated_noise` | `avid_r2d2` | `hybrid_a` | 256 | [19, 5] | no | `0.0152` / `0.0796` | `[1012, 409, 516]` | `[1012, 186, 194]` | 2/36 | `14` / `0x90F84F72` | `Z4Z5` (`0x030`) | 5.981 vs 9.448 (-3.467 pp) |
| `correlated_noise` | `avid_r2d2` | `hybrid_ab` | 256 | [19, 5] | no | `0.0152` / `0.0796` | `[1012, 409, 516]` | `[1012, 186, 194]` | 2/36 | `14` / `0x90F84F72` | `Z4Z5` (`0x030`) | 5.981 vs 9.448 (-3.467 pp) |
| `correlated_noise` | `joint_dp_proj` | `hybrid_ab` | 256 | [19, 5] | no | `0.0118` / `0.0482` | `[958, 522, 686]` | `[958, 367, 367]` | 2/32 | `11` / `0xA0FD3620` | `Z4Z5` (`0x030`) | 4.688 vs 9.448 (-4.760 pp) |

## Interpretation & Key Verification Points
- On **`alias_single_hot_matched`** (`g=4` labeled counts `[l=0, l=1] = [3, 26]`, i.e., `26/29` single-qubit `Z_3` outcomes): `veto` sets bit 4 in `label_veto_mask` (`0x1054`), blocking the pair-projection rule on `s_x = 0x04`. `hybrid_a` disables the veto mask (`pair_rule_veto_mask_ = 0`) and relies on the 32-state `(s, l)` likelihood fit alone. `hybrid_ab` applies **both** the 32-state fit and the Wilson veto.
- On **`correlated_noise`** (true hot pair `Z_4 Z_5`), bit 4 is **not** vetoed, so pair projection lowers `Z_4`/`Z_5` and raises `Z_3`, flipping the `s_x = 0x04` decision to `Z4Z5` (`0x030`) and halving LER vs static.
- **Boundary:** `bridge_mode` is `cpp_cycle_exact_reference_fallback` (simulation only; no physical FPGA readback).
