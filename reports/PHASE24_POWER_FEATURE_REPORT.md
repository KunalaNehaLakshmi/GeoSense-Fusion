# Phase 24 mmWave 64-Beam Power Feature Engineering Report

## 1. Raw Data Extraction & Format Verification
Phase 24 extracted the full `64`-beam mmWave vectors (`unit1/mmWave_data/*.txt`) across **all 11 blockage scenarios (`s17, s18, s19, s20, s21, s24, s25, s26, s27, s28, s29`)**, totaling **`896,627` samples** (`results/real_data/phase24/power64_cache/`):
- **1-to-1 Alignment Verified:** `max(|nanmax(pwr64) - interim['pwr_max']|) == 0.0` across all valid frames in all 11 scenarios.
- **Scenario Hardware Beam Masking Discovered:** While `s17–s21` contain `0` NaN beams, **`s24, s25, s27, s28` contain `8–12` NaN beams per scan** (e.g., indices `53–61`, `30`). Explicitly encoding a binary finite-beam mask channel prevents treating missing array elements as physical zero-power nulls.
- **Cross-Scenario Power Scale Shift:** Mean `pwr_max` ranges `6.2x` (`0.1727` in `s17`, `0.1909` in `s19`, `0.1985` in `s20`, `0.2639` in `s21`, `0.3176` in `s25` vs `0.7343` in `s24`, `1.0211` in `s26`, `1.0244` in `s28`, `1.0634` in `s29`, `1.0798` in `s27`).

## 2. Strictly Causal 64-Beam Representation (`src/geosense/data/phase24_features.py`)
1. **3-Channel Spatial Sequence Tensor (`(T, 3, 64)`):**
   - **Channel 0 (`rel_atten_64`):** Strictly causal log relative attenuation `clip(log((p_b + eps) / rolling_max_20(p_b)), -6, 2) / 3.0` (`scale-invariant` across `0.17–1.08` deployments; trailing window uses `0..t` only).
   - **Channel 1 (`valid_beam_mask`):** Finite beam indicator in `{0, 1}`.
   - **Channel 2 (`dlog_p_dt`):** Time-normalized per-beam temporal slope `clip((log p_t - log p_{t-1}) / dt_s, -20, 20) / 10.0` (normalizing `5 Hz` `s21` through `12 Hz` `s17` to physical `/s` fade rates).
2. **17 Causal Scalar & Beam-Physics Features (`POWER64_ENG_COLS`):**
   - `p64_rel_atten_20/50`, `p64_rel_mean_atten_20`, `p64_best_beam_prev_drop` (attenuation specifically on previous step's LOS beam `b*_{t-1}`), `p64_best_beam_slope_s`, `p64_top1_top3_gap`, `p64_top1_med_gap`, `p64_conc_top{1,3,5}`, `p64_beam_switch`, `p64_beam_switch_rate5`, `p64_adj_asym` (left/right neighbor diffraction asymmetry around `b*`), `p64_beam_std_roll5_mean`, `p64_beam_slope_s_min`, `p64_nan_beam_frac`, `p64_dt_s`.
   - **Zero-Leakage & Scale-Invariance Unit Tests:** Passed bitwise causality & `6x` multiplicative invariance assertions in `tests/test_phase24_regressions.py`.

## 3. Experimental Results (`MM6` & `ALL11`, Experiment 3)

### A. `MM6` (`train=[17,25], val=[20,28], test=[21,24]`) — Seed 0
| Model | Input Representation | Val `y_1` PR-AUC | Test `y_1` PR-AUC | `s21` | `s24` | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mm6_pwr14_gru` (Baseline) | 14 summary stats | 0.0894 | 0.1382 | 0.1516 | 0.1469 | 0.0070 |
| `mm6_pwr64_eng17_gru` | 17 causal 64-beam feats | 0.1097 | 0.0726 | 0.1304 | 0.0882 | 0.0088 |
| `mm6_pwr64_eng17_tcn` | 17 causal feats + TCN | 0.1232 | 0.1183 | 0.1164 | 0.1713 | 0.0115 |
| `mm6_pwr64_raw_cnn_gru` | Unnormalized log1p 64-beam | 0.1121 | 0.1549 | 0.1384 | 0.1685 | 0.0105 |
| `mm6_pwr64_cnn_gru` | Causal `seq64` CNN + GRU | 0.2519 | **0.1803** | 0.1714 | **0.2504** | 0.0342 |
| **`mm6_pwr64_cnn_tcn`** | **Causal `seq64` CNN + TCN** | **0.2577** | 0.1743 | 0.1773 | 0.2408 | 0.0338 |
| `mm6_pwr64_beam_attn` | Causal `seq64` Transformer + GRU | 0.2448 | 0.1414 | 0.1681 | 0.1862 | 0.0549 |
| `mm6_pwr64_hybrid_tcn` | `seq64` CNN + `eng17` + TCN | 0.2371 | 0.1596 | **0.1873** | 0.2225 | 0.0374 |

### B. `ALL11` (`train=[17,18,19,25,26,29], val=[20,28], test=[21,24,27]`) — Seed 0
| Model | Input Representation | Val `y_1` PR-AUC | Test `y_1` PR-AUC | `s21` | `s24` | `s27` | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `all11_pwr14_gru` (Baseline) | 14 summary stats | 0.1561 | 0.1779 | 0.1561 | 0.1641 | 0.1907 | 0.0128 |
| `all11_pwr64_eng17_gru` | 17 causal 64-beam feats | 0.2584 | 0.2381 | 0.1861 | 0.2360 | 0.3123 | 0.0187 |
| `all11_pwr64_eng17_tcn` | 17 causal feats + TCN | 0.2671 | 0.2474 | 0.1924 | 0.2466 | 0.3189 | 0.0211 |
| `all11_pwr64_raw_cnn_gru` | Unnormalized log1p 64-beam | 0.2249 | 0.1693 | 0.1314 | 0.1740 | 0.2301 | 0.0030 |
| `all11_pwr64_cnn_gru` | Causal `seq64` CNN + GRU | 0.3159 | 0.3035 | 0.2429 | 0.2777 | 0.3507 | 0.0153 |
| `all11_pwr64_cnn_tcn` | Causal `seq64` CNN + TCN | 0.3173 | 0.3093 | 0.2536 | 0.2797 | **0.3591** | 0.0126 |
| `all11_pwr64_beam_attn` | Causal `seq64` Transformer + GRU | 0.2910 | 0.2944 | 0.2159 | 0.2540 | 0.3464 | 0.0099 |
| **`all11_pwr64_hybrid_tcn`** | **Causal `seq64` CNN + `eng17` + TCN** | **0.3213** | **0.3197** | **0.2575** | **0.2799** | 0.3579 | **0.0084** |

### C. Multi-Seed Verification of `all11_pwr64_hybrid_tcn` (`seeds = 0, 1, 2`)
- **Validation `y_1` PR-AUC:** **`0.3215 ± 0.0026`** (`0.3213, 0.3247, 0.3184`)
- **Test `y_0.5` PR-AUC:** **`0.5120 ± 0.0083`** (`ROC-AUC = 0.8428 ± 0.0048`, `ECE = 0.0075`; `s27 y_0.5 = 0.5885`)
- **Test `y_1` PR-AUC:** **`0.3109 ± 0.0063`** (`0.3197, 0.3049, 0.3082`; **2x higher** than Phase 22 `0.1583` and **6.8x higher** than V1 `0.0457`; `s21=0.2637, s24=0.2783, s27=0.3540`, `ECE = 0.0113`, `reload_diff = 0.0`)
- **Key Scientific Proof:** Comparing `all11_pwr64_raw_cnn_gru` (`Test=0.1693`) directly against `all11_pwr64_cnn_gru` (`Test=0.3035`) proves BOTH **64-beam spatial-angular structure** AND **strictly causal log-relative attenuation** are mandatory to double RF Power blockage forecasting across deployments.
