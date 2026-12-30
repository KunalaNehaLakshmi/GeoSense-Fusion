# Phase 25 ALL11 Generalization, 6-Subset Matrix & Regime-Aware Calibration Report

**Script:** [phase25_stage_f_all11_generalization.py](../scripts/phase25_stage_f_all11_generalization.py)  
**Model Class:** `SpatialPower64PlusLidarResidual`  
**Summary Artifact:** [stage_f_summary.json](../results/real_data/phase25/stage_f_all11/stage_f_summary.json)

---

## 1. Controlled 6-Subset ALL11 Benchmark (Train `[17,18,19,25,26,29]` / Val `[20,28]` / Test `[21,24,27]`)

All 6 modality subsets used identical causal `POWER64_P25_COLS` (25), `LIDAR_FEATS` (11), and `GPS_FEATS` (6) splits with **Validation-only Regime-Aware Platt calibration (`lid_ok==0` vs `lid_ok==1`)**.

| Modality Subset | Val Comb `y_1` | Val `s20` (`no_lid`) | Val `s28` (`with_lid`) | Test `y_0.5` | Test `y_1` | Test `s21` (`no_lid`) | Test `s24` | Test `s27` | Test `y_1` ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all11_sub_power25_only` | 0.2740 | 0.1699 | 0.3574 | 0.4096 | 0.2450 | 0.1974 | 0.2450 | 0.3062 | 0.0100 |
| `all11_sub_lidar_only` | 0.2036 | 0.0710 | 0.3575 | 0.5758 | 0.5395 | 0.0847 | 0.5254 | 0.6888 | 0.0143 |
| `all11_sub_power_lidar` | 0.3137 | 0.1538 | 0.4842 | **0.6487** | 0.5456 | 0.1840 | 0.4647 | 0.6998 | 0.0104 |
| `all11_sub_power_gps` | 0.2813 | **0.1707** | 0.3713 | 0.4291 | 0.2530 | 0.2049 | 0.2381 | 0.3161 | **0.0092** |
| `all11_sub_lidar_gps` | 0.2213 | 0.0710 | 0.3959 | 0.5691 | 0.5422 | 0.0847 | **0.5613** | 0.6800 | 0.0129 |
| `all11_sub_power_lidar_gps` | **0.3411** | 0.1700 | **0.5092** | 0.6428 | **0.5473** | **0.2065** | 0.4815 | **0.7166** | 0.0118 |

**Key observation:** LiDAR-only collapses completely (`0.0710` / `0.0847`, random baseline) whenever 2D LiDAR is absent (`s20`, `s21`), proving non-LiDAR resilience depends entirely on the 64-beam mmWave representation.

---

## 2. Missing-Modality-Aware Architecture & Regime Calibration Comparison

To resolve the Part 3 ALL11 failure (starved LiDAR-absent pathway + cross-regime calibration interference), Phase 25 compared 6 fusion + calibration strategies strictly on Validation `[20, 28]`:

| Architecture & Calibration | Val Mean PR-AUC | Val `y_1` | Val `s20` (`no_lid`) | Val `s28` (`with_lid`) | Test `y_0.5` | Test `y_1` | Test `s21` | Test `s24` | Test `s27` | Test `y_1` ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all11_gated_tcn_globcal` (Global Platt) | 0.2928 | 0.2802 | 0.1576 | 0.4979 | 0.6079 | 0.5237 | 0.1706 | 0.5029 | 0.6955 | 0.0168 |
| `all11_mod_tcn_gated_regcal` | 0.2963 | 0.2481 | 0.1449 | 0.4769 | 0.6321 | 0.5041 | 0.1630 | 0.5139 | 0.6726 | 0.0215 |
| `all11_late_fusion_regcal` | 0.3791 | 0.3601 | 0.1557 | 0.5675 | 0.6316 | 0.5289 | 0.1853 | 0.4333 | **0.7007** | 0.0304 |
| `all11_rel_residual_tab_regcal` | 0.3524 | 0.3279 | 0.1494 | 0.5197 | 0.6343 | 0.4934 | 0.1683 | 0.4207 | 0.6744 | 0.0169 |
| `all11_cross_attn_regcal` | 0.3447 | 0.3284 | 0.1483 | 0.5130 | 0.6100 | 0.5369 | 0.1650 | 0.4737 | 0.6778 | **0.0118** |
| **`all11_spatial_p64_lidar_res`** *(Val Winner)* | **0.4492** | **0.4327** | **0.2507** | **0.6005** | **0.7043** | **0.6059** | **0.3108** | **0.5932** | 0.6981 | 0.0121 |

### Why `SpatialPower64PlusLidarResidual` Won Decisively
1. **Primary Spatial 64-Beam Anchor (`ResBeam64SpatialEncoder`):** Power is *always* present across all 11 scenarios (`pwr_valid = 1`) and is never dropped during training, giving `s20`/`s21` full spatial beam representation (`Val s20: 0.1614 -> 0.2507`, `Test s21: 0.1966 -> 0.3108`).
2. **Gated Optional LiDAR Residual:** 2D LiDAR features feed *only* an additive gated residual (`logit = z_power + alpha * gate(lidar) * lid_avail`) with `20%` training LiDAR dropout — eliminating gradient starvation on the non-LiDAR branch.
3. **Regime-Aware Val Platt Calibration:** Separate calibrators for `no_lid` vs `with_lid` prevent mixed-regime logit distortion (`Test ECE = 0.0121`).

---

## 3. 3-Seed Verification (`seeds = 0, 1, 2`)

| Model | Val `y_1` (Mean ± Std) | Val `s20` Mean | Val `s28` Mean | Test `y_0.5` Mean | Test `y_1` (Mean ± Std) | `s21` `y_1` Mean | `s24` `y_1` Mean | `s27` `y_1` Mean | Test `y_1` ECE Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 22 (`all11_l2d_pwr_gps` s0) | — | — | — | — | `0.5587` | — | — | — | — |
| Phase 24 (`all11_p24_l2d_pwr64_bal25`) | `0.2613 ± 0.0310` | `~0.1614` | `~0.4769` | `0.6258` | `0.5214 ± 0.0124` | `0.1966` | `0.4660` | `0.7131` | `0.0193` |
| **Phase 25 (`all11_spatial_p64_lidar_res`)** | **`0.4253 ± 0.0167`** | **`0.2485`** | **`0.5995`** | **`0.6860`** | **`0.5804 ± 0.0304`** | **`0.2995`** | **`0.5271`** | `0.6987` | **`0.0159`** |
| **Net Gain vs Phase 24** | **`+0.1640`** | **`+0.0871`** | **`+0.1226`** | **`+0.0602`** | **`+0.0590`** | **`+0.1029` (`+52%`)** | **`+0.0611`** | `-0.0144` | **`-0.0034`** |

**Conclusion:** `all11_spatial_p64_lidar_res` resolves the Val-vs-Test branch-collapse pathology, boosts combined Val PR-AUC by `+0.1640`, boosts weakest-scenario `s21` by `+52%` relative (`0.1966 -> 0.2995`), and pushes held-out Test `1s` PR-AUC to `0.5804 ± 0.0304` (Seed 0: `0.6059`), surpassing both Phase 24 (`0.5214`) and Phase 22 (`0.5587`).
