# Radar Signal Processing & Learning Report

**Module Paths:** [radar.py](../src/geosense/sensors/radar.py), [sensor_encoders.py](../src/geosense/models/sensor_encoders.py), [run_radar_and_lidar3d_pipeline.py](../scripts/run_radar_and_lidar3d_pipeline.py)  
**Datasets Verified:** DeepSense 6G Scenario 9 (`(4, 256, 128) complex64` `.mat`, `N=1,217` cached) and Scenarios 31–34 (`(4, 256, 250) complex64` `.npy`, `N=8,153` cached across `s31–s34`)  
**Status Summary:** **Implemented** | **Unit Tested** | **Real-Data Executed** | **Trained & Evaluated on Auxiliary Tasks** | **Blocked for Supervised Blockage Prediction (No Radar Blockage Dataset)**

---

## 1. Signal Processing Pipeline Implemented

Upgraded [src/geosense/sensors/radar.py](../src/geosense/sensors/radar.py) while maintaining `range_doppler_map` and `remove_static_clutter` backward compatibility:
1. **Multi-Antenna Range-Doppler Cube (`range_doppler_cube`):** Transposes DeepSense `(4, 256, N_chirps)` IQ cubes cleanly, subtracts zero-Doppler static clutter (`MTI`), applies 2D Hann windowing, and runs Range FFT + Doppler FFT (`fftshift`) across all `4` RX antennas.
2. **2D CA-CFAR Detector (`ca_cfar_2d`):** Integral-image Cell-Averaging CFAR (`guard=(2,2)`, `train=(4,4)`, `threshold_scale=5.0`) + `3x3` non-maximum suppression producing per-bin SNR maps and CFAR target peaks (`11.0–24.3` mean peaks/frame across `s09, s31–34`).
3. **4-Antenna Angle-of-Arrival Beamforming (`angle_of_arrival_spectrum`):** Bartlett and diagonal-loaded Capon (MVDR) ULA spatial beamforming (nominal $\lambda/2$ spacing; uncertainty inversely proportional to peak-to-median contrast).
4. **Feature & Tensor Outputs (`extract_radar_features_and_map`):** Emits `2`-channel log-Range-Doppler + CFAR SNR maps `(2, 64, 64)`, CFAR point clouds `(32, 4)` (`[range_norm, doppler_norm, sin(AoA), snr_db]`), and `36`-dim range/Doppler/micro-Doppler physical vectors.

---

## 2. Auxiliary Learning Experiments (Real Data, No Fabricated Blockage Labels)

Because **zero explicit blockage scenarios (`s16–21, s24–29`) contain Radar**, models were trained on genuine auxiliary sensing targets in `s31–34` (moving `unit2` TX vehicle + mmWave beam sectors `unit1_beam`):

### A. Cross-Scenario Holdout (`Train = s31, s33` -> `Val = s34` -> `Test = s32`)
| Model | Params | Time (s) | Test Range MAE (m) | Test XY Err (m) | Test $R^2$ |
|---|---:|---:|---:|---:|---:|
| `radar_cfar_aoa_gru` | `31,683` | `22.61` | `9.584` | `14.472` | `-0.0367` |
| `radar_2d_cnn_single` | `93,795` | `22.21` | **`9.332`** | `18.660` | `-0.0544` |
| `radar_cnn_gru` | `81,507` | `104.27` | `10.440` | `15.072` | `-0.5123` |
| `radar_cnn_tcn` | `135,587` | `106.19` | `10.129` | `15.079` | `-0.3460` |
| `radar_transformer_tf` | `150,787` | `48.64` | `10.015` | `29.081` | `-0.1207` |
| `radar_pointnet_gru` | `28,531` | `8.08` | `9.737` | `20.568` | `-0.0902` |
| `radar_cnn_gru_beam8_cls` | `81,832` | `103.99` | — | — | `10.27%` Top-1 (`Val=34.02%`) |

Zero-shot `s31+s33 -> s09` (`(4, 256, 128)`) Range MAE: `47.643 m` (confirming radar chirps/road geometry differ drastically across scenario deployments).

### B. Episode-Grouped Disjoint Evaluation (`Same Roadside Orientations, Held-Out Episodes across s31–34`)
Diagnosed in [check_radar_lidar3d_domain.py](../scripts/check_radar_lidar3d_domain.py) ([episode_split_diagnostics.json](../results/real_data/radar_lidar3d/episode_split_diagnostics.json)):
- **`radar_cnn_gru_beam8`:** **`35.22%` Top-1** / **`52.00%` Top-2** 8-sector mmWave beam accuracy (`2.8×` random baseline `12.5%`).
- **Physical Limitation Identified:** Street-intersection Radar sees *all* ambient vehicles without knowing which reflection belongs to `unit2`, and global East/North `(dx, dy)` rotates across scenario deployments, limiting single-target GPS range regression (`MAE ~10 m` vs `11–15 m` range std) while preserving strong angular sector correlation (`52%` Top-2) when sensor orientation is consistent.

---

## 3. Blockers for Supervised Radar Blockage Prediction
No DeepSense 6G archive in `data/raw/` ships synchronized 4-antenna Radar IQ alongside `unit1_blockage`. Completing supervised Radar blockage fusion requires a dataset containing co-located Radar IQ (`unit1_radar`) + calibrated array geometry + explicit link blockage timestamps.
