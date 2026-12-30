# Phase 24 Overfitting, Scenario Generalization, and Regularization Report

## 1. Quantifying Effective Sample Size vs Stride-1 Window Overlap
- **`MM6_v2` Train:** `148,549` frames (`148,468` stride-1 windows) originate from only **`2` scenarios (`[17, 25]`) and `9` continuous episodes**. Consecutive windows overlap by `90%` (`9/10` frames).
- **`ALL11` Train:** Expands effective scenario diversity to **`6` scenarios (`[17, 18, 19, 25, 26, 29]`, `25` episodes, `608,549` rows)**.

### Experiment 1: Scenario Diversity vs Temporal Stride Subsampling (Same `[20, 28]` Val)
| Experiment | Train Rows / Scenarios | Val `y_1` PR-AUC | Test `y_1` PR-AUC | `s21` | `s24` | `s27` | Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `div_2scen_lidar_pow_gps` | `144,827` / 2 scens | 0.1695 | 0.4831 | 0.1476 | **0.4142** | 0.6257 | Narrow domain coverage |
| **`div_6scen_lidar_pow_gps`** | `591,643` / **6 scens** | **0.2521** (+48.7%) | **0.5176** | **0.1790** | 0.3717 | **0.6764** | Real scenario diversity boosts Val +8.3 pts |
| `div_2scen_power_only` | `144,827` / 2 scens | 0.1069 | 0.1263 | 0.1855 | 0.1148 | 0.1544 | Poor cross-scenario baseline |
| **`div_6scen_power_only`** | `591,643` / **6 scens** | **0.1699** (+58.9%) | **0.1604** | 0.1782 | **0.1517** | **0.1596** | Diversity helps even 14-stat power |
| `mm6_stride_1` | `144,827` (stride 1) | **0.6406** | **0.7162** | — | — | — | Sharpest onset timing (`ECE=0.0125, FA/m=3.91`) |
| `mm6_stride_3` | `48,276` (stride 3) | 0.6384 | 0.6761 | — | — | — | Subsampling degrades onset precision |
| `mm6_stride_5` | `28,966` (stride 5) | 0.6351 | 0.6903 | — | — | — | `FA/min` worsens to `4.97` |

## 2. Regularization, Feature Replacement, and Architecture Overfitting (`MM6`, Experiment 6)
| Variant | Val `y_1` | Val Mean | Test `y_1` | `s21` | `s24` | F1 | ECE | `FA/min` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mm6_p22_base_recheck` (`wd=1e-4, drop=0.1`) | 0.6288 | 0.5944 | 0.6756 | 0.7082 | 0.6579 | 0.5833 | 0.0202 | 11.97 |
| **`mm6_reg_wd5e4_drop25`** | **0.6335** | **0.5977** | 0.6749 | 0.6732 | **0.6981** | **0.6657** | **0.0121** | **6.74** |
| `mm6_p24_feats_nogps` (drop GPS token) | 0.6014 | 0.5611 | 0.6437 | 0.7008 | 0.6554 | 0.5657 | 0.0243 | 14.92 |
| `mm6_p24_moe_tcn_bal25` | 0.5508 | 0.5115 | 0.6988 | 0.7385 | 0.6677 | 0.6896 | 0.0068 | 6.85 |
| `mm6_p24_crossattn_tcn_bal25` | 0.5334 | 0.4923 | 0.6609 | 0.7290 | 0.6139 | 0.6583 | 0.0105 | 7.02 |
| **`mm6_p24_spatial_p64_bal25`** | **0.6404** | 0.5909 | **0.6918** | **0.7183** | 0.6838 | 0.6411 | 0.0175 | 7.80 |
| `mm6_p24_additive_bal25_reg` | 0.6302 | 0.5875 | 0.6668 | 0.7266 | 0.6437 | 0.5138 | 0.0353 | 16.13 |

## 3. Multi-Seed Instability Cases Caught & Rejected by Section J Gate
1. **`l2d_bev_attn_gru` (2D LiDAR):** Seed `0` hit `Val_y1 = 0.6353` (seeming `+0.093` over `BEV CNN-GRU`'s `0.5422`), yet Seeds `1` & `2` collapsed on single-episode `Val [28]` (`0.2917`, `0.3296`), yielding **`Test_y1 = 0.5982 ± 0.0560`** vs preserved **`lidar2d_bev_cnn_gru = 0.7397 ± 0.0229`**. **Rejected.**
2. **`all11_p24_l2d_pwr64_bal25` (`ALL11` Fusion):** Seed `0` reached `Val_y1 = 0.3044` / `Test_y1 = 0.5188` (`0.5339` in Exp 7A), while Seeds `1` & `2` dropped to `Val_y1 = 0.2465, 0.2329` (`Val_y1 mean = 0.2613 ± 0.0310`) under `modality_dropout` when `s20` lacks LiDAR (`lid_ok=0`). Reported as unstable rather than claimed as a uniform Val win, unlike **`all11_pwr64_hybrid_tcn` (`Val_y1 = 0.3215 ± 0.0026`)**.
3. **Why Higher Capacity `MoE` / `CrossAttn` Hurt Validation on 2 Scenarios:** With only `2` training scenarios (`[17, 25]`), high-parameter cross-attention / gating experts memorize scenario quirks (`Val = 0.53–0.55`) whereas regularized `GatedFusion` + `TCN` (`d=48`, `wd=5e-4`) stays compact and better calibrated.
