# Phase 24 GPS, Geometry, and 2D LiDAR Feature Report

## 1. Root-Cause Proof of GPS Failure in Blockage Scenarios (Phase E)
1. **Static Deployment Check:** Across ALL 11 blockage scenarios (`s17–s29`), `gps_dx_std = 0.0 m`, `gps_dy_std = 0.0 m`, `u2_lat_std = 0.0` (stationary Tx & Rx infrastructure). Meanwhile, mobile beam-prediction scenarios (`s9, s31–s34`) exhibit true motion (`gps_dist_span = 6.09–98.78 m`, `gps_dx_std = 10.37–18.13 m`) but carry no blockage labels.
2. **Per-Scenario Shortcut Proof:** V1 `gps_gru_s0` scored **`ROC-AUC = 0.5000` inside `s21` AND `ROC-AUC = 0.5000` inside `s24`** (pure chance), achieving `0.5989` combined ROC-AUC (`0.0698` PR-AUC) solely by memorizing scenario base rates (`8.47%` in `s21` vs `3.89%` in `s24`).

### Experiment 4A: Controlled GPS Ablation (`MM6` & `ALL11`, Seed 0)
| Config | Val `y_1` PR-AUC | Test `y_1` PR-AUC | `s21` | `s24` | `s27` | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `mm6_with_gps` | 0.6377 | 0.7030 | 0.6841 | 0.7270 | — | Static GPS allows scenario memorization |
| **`mm6_gps_zeroed`** | **0.6506** | **0.7051** | **0.7005** | 0.7043 | — | Zeroing static GPS (same fusion capacity) boosts Val +`0.0129` & `s21` +`0.0164` |
| `mm6_drop_gps` | 0.5991 | 0.6629 | 0.6866 | 0.6786 | — | Dropping slot (`M=5->4`) alters `modality_dropout(0.25)` effective keep rate |
| `all11_with_gps` | **0.2715** | 0.4858 | 0.1769 | 0.3452 | 0.6622 | Static GPS biases Val (`s20`/`s28` scale) |
| `all11_drop_gps` | 0.2420 | **0.4981** | **0.1789** | **0.3903** | **0.6850** | Removing static GPS improves ALL THREE unseen test scenarios |

## 2. 2D LiDAR Architectures & `s24` vs `s27` Failure Analysis (Phase G, Experiment 4B)
Evaluated strictly on `lidar2d_cache` (`Train=[25,26,29]`, `Val=[28]`, `Test=[24,27]`), preserving Phase 22's `lidar2d_bev_cnn_gru` (`0.7397` 3-seed) untouched:

| Architecture (Seed 0) | Val `y_1` PR-AUC | Combined Test `y_1` | `s24 y_1` | `s27 y_1` | ECE | Handoff `FA/min` | Multi-Seed Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`l2d_bev_cnn_gru` (Baseline)** | 0.5422 | **0.7409** | **0.7528** | **0.7616** | 0.0308 | **1.45** | **RETAINED (`0.7397 ± 0.0229`)** |
| `l2d_polar_cnn_gru` | 0.4752 | 0.3713 | **0.0862** | 0.5392 | 0.0630 | 37.76 | Rejected (`s24` SCR saturation) |
| `l2d_pointnet_gru` | 0.2297 | 0.3881 | 0.3280 | 0.4303 | 0.0274 | 14.75 | Rejected (subsampling loss) |
| `l2d_bev_cnn_tcn` | 0.5573 | 0.6295 | 0.6561 | 0.7279 | **0.0063** | 2.70 | Overfits `Val [28]` vs GRU |
| `l2d_bev_attn_gru` | **0.6353** (s0) | 0.6751 (s0) | 0.6051 | 0.7258 | 0.0155 | 2.82 | **REJECTED in 3-Seed (`0.5982 ± 0.056`)** |
| `l2d_bev_attn_xfmr` | 0.4553 | 0.6941 | 0.7470 | 0.7472 | 0.0143 | 10.05 | High false alarm rate (`10.05/min`) |

### Why `PolarCNN` Collapsed on `s24` (`0.0862`) & `BEV Attn` Failed 3-Seed Gate:
1. **`s24` vs `s27` Domain Shift Quantified:** From `phase24_diagnostics.json`, `s24` has **7.2x denser `SCR` moving-object returns** (`bev_ch1_scr_mean = 0.01346`, `polar_ch1_scrdens_mean = 0.2742`) than `s27` (`0.00188` / `0.0341`), while `s29` drops to `0.00093` (`9.27%` empty SCR frames). `PolarCNN`'s global `AdaptiveAvgPool1d(1)` sums dense clutter across all azimuth bins, triggering `37.76 FA/min` and `0.0862` PR-AUC on `s24`. Cartesian `(x, y)` `25m x 25m` BEV grids isolate the TX-RX corridor spatially (`s24=0.7528, s27=0.7616, FA/min=1.45`).
2. **Multi-Seed Gate Caught Single-Seed Fluke:** While `l2d_bev_attn_gru` scored `Val_y1 = 0.6353` on `seed=0`, seeds `1` and `2` fell to `0.2917` and `0.3296` on single-episode `Val [28]` (`Test 3-seed = 0.5982 ± 0.0560`, vs preserved `BEV CNN-GRU = 0.7397 ± 0.0229`). Note also that **no verified camera-to-LiDAR calibration matrices (`K, T_cam_lidar`) exist in the 33 ZIP archives**, so geometric fusion remains strictly separate without fabricated projections.
