# 2D LiDAR Implementation & Blockage Benchmark Report

**Module Paths:** [lidar2d.py](../src/geosense/sensors/lidar2d.py), [sensor_encoders.py](../src/geosense/models/sensor_encoders.py), [run_lidar2d_benchmark.py](../scripts/run_lidar2d_benchmark.py)  
**Datasets Used:** Real DeepSense 6G blockage scenarios `24–29` (`90,000` contiguous frames cached from `unit1/LiDAR_data` `460x2` raw & `unit1/LiDAR_SCR_data` `216x2` SCR polar `.mat` files, repairing `s29`'s `.npy -> .mat` CSV mismatch)  
**Status Summary:** **Implemented** | **Unit Tested** | **Real-Data Executed** | **Trained** | **Evaluated** | **Research Validated**

---

## 1. Implemented 2D LiDAR Representations

Upgraded beyond scalar range heuristics (`min_range`, `p10`) in [src/geosense/sensors/lidar2d.py](../src/geosense/sensors/lidar2d.py):
1. **`polar_to_cartesian`:** Range-filtered polar $(r, \theta) \to (x, y)$ conversion.
2. **`polar_profile_64`:** `32`-bin circular azimuth profile `(2, 32)` stacking inverse proximity (`1 - r_min/40`) and SCR clutter-removed point density.
3. **`lidar2d_bev_grid`:** `2`-channel Cartesian Bird's-Eye-View occupancy grid `(2, 32, 32)` over $[-25, 25]\text{ m}$ (ch0=raw static+dynamic occupancy, ch1=SCR moving-object density).
4. **`sample_lidar2d_points`:** Fixed-size `(64, 4)` normalized point representation `[x_norm, y_norm, r_norm, is_scr]` prioritizing SCR dynamic obstacles.

---

## 2. Unseen-Scenario Test Results (`Train=[25,26,29]`, `Val=[28]`, `Test=[24,27]`, **2D LiDAR Only**)

Evaluated strictly on held-out scenarios `24` & `27` with **zero camera, zero power, and zero GPS inputs** ([lidar2d_benchmark.json](../results/real_data/lidar2d/lidar2d_benchmark.json)):

| Architecture | Params | Time (s) | Val Mean AP | `0.5 s` PR-AUC (`AUC`) | `1.0 s` PR-AUC (`AUC`) | `2.0 s` PR-AUC (`AUC`) | `1.0 s` F1 |
|---|---:|---:|---:|---|---|---|---|
| `lidar2d_handcrafted_gru` | `25,923` | `81.98` | `0.3284` | `0.3755` (`0.8262`) | `0.4065` (`0.7844`) | `0.3282` (`0.6587`) | `0.2929` |
| `lidar2d_polar_cnn_gru` | `36,003` | `82.47` | **`0.5077`** | `0.3884` (`0.8373`) | `0.3749` (`0.7522`) | `0.3529` (`0.7005`) | `0.3482` |
| `lidar2d_polar_cnn_tcn` | `90,083` | `138.23` | `0.4969` | `0.4362` (`0.8560`) | `0.3952` (`0.7502`) | `0.3055` (`0.6413`) | `0.3816` |
| `lidar2d_pointnet_gru` | `28,531` | `71.09` | `0.1762` | `0.3765` (`0.8889`) | `0.4201` (`0.8415`) | `0.3872` (`0.7407`) | `0.3055` |
| **`lidar2d_bev_cnn_gru`** | `63,739` | `168.55` | `0.4959` | **`0.8034` (`0.9711`)** | **`0.7536` (`0.9044`)** | **`0.5207` (`0.7443`)** | **`0.4921`** |

---

## 3. Key Research Finding

Converting 2D polar LiDAR into a **Cartesian 2-channel BEV occupancy tensor `(2, 32, 32)`** fed to a 2D CNN + GRU (`lidar2d_bev_cnn_gru`) achieves **`0.8034` PR-AUC (`0.9711` ROC-AUC) @ 0.5 s** and **`0.7536` PR-AUC (`0.9044` ROC-AUC) @ 1.0 s** across completely unseen test intersections (`s24, s27`) using **2D LiDAR alone**—nearly doubling the `1.0 s` PR-AUC of handcrafted LiDAR summary features (`0.4065`). Plot saved in [lidar2d_architecture_comparison.png](../results/figures/lidar2d_architecture_comparison.png).
