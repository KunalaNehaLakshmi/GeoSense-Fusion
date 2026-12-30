# Phase 24 Root-Cause Analysis Report

## 1. Executive Summary
Phase 24 audited the GeoSense-Fusion codebase, feature caches, raw DeepSense6G ZIP archives (`scenario16..29`), saved Phase 21/22/23 checkpoints, and V1/V2 split manifests to diagnose why baseline models exhibited weak cross-scenario generalization, poor standalone Power/GPS performance, and single-seed variance. All six benchmark baselines were reproduced verbatim before any model changes were made.

## 2. Reproduced Baselines (Zero-Modification Verification)
All saved checkpoints loaded with exact prediction match (`reload_max_abs_diff = 0.0` on Phase 22 checkpoints) and verified SHA256 digests recorded in `results/real_data/phase24/phase24_baseline_and_data_audit.json`:

| Track / Model | Phase / Split | Reported / Verified `y_1` PR-AUC | Key Diagnostic Observation |
| :--- | :--- | :---: | :--- |
| Multimodal Gated-TCN (`mm6_all_gated_tcn_d48`) | Phase 22 (`multimodal_6_scenarios_v2`) | **0.7053** (`0.7020, 0.6778, 0.7360`) | Trained on only 2 scenarios (`[17, 25]`); static GPS leaked scenario ID |
| 2D LiDAR BEV CNN-GRU (`lidar2d_bev_cnn_gru`) | Phase 22 (`lidar2d_cache`) | **0.7397** (`0.7394, 0.7118, 0.7680`) | Strong cross-scenario spatial baseline on `s24` and `s27` |
| Camera-Only GRU (`mm6_camera_only`) | Phase 22 (`multimodal_6_scenarios_v2`) | **0.6792** | Bottlenecked by DeepSORT track loss & unnormalized per-frame velocities |
| Power-Only GRU (`power_gru_s0`) | V1 / Phase 22 (`mm6` / `all11`) | **0.0457** (V1) / `0.0543` (`mm6`) / `0.1583` (`all11`) | Threw away 63/64 beams + suffered 6.2x cross-scenario RF power shift |
| GPS-Only GRU (`gps_gru_s0`) | V1 (`multimodal_6_scenarios`) | **0.0698** (`ROC=0.5989`) | Within-scenario `ROC-AUC = 0.5000` on BOTH `s21` and `s24` (random chance) |
| All-11 LiDAR+Power+GPS (`all11_lidar2d_power_gps`) | Phase 22 (`all_11_scenarios_sensor`) | **0.5587** | Power features lacked causal normalization; `s21` has 0% LiDAR |

## 3. Six Quantified Root Causes

### Root Cause 1: Severe Scenario Diversity Bottleneck & Overlapping Window Redundancy
- `multimodal_6_scenarios_v2` contains **only `2` independent training scenarios (`[17, 25]`, `9` episodes)** across `148,549` rows (`148,468` stride-1 overlapping windows).
- Increasing real training scenario diversity from `2` to `6` (`[17,18,19,25,26,29]` in Experiment 1 on identical Val `[20,28]`) boosted `Val y_1` PR-AUC by **+48.7%** (`0.1695 -> 0.2521`) for sensor fusion and **+58.9%** (`0.1069 -> 0.1699`) for 14-stat power. By contrast, subsampling temporal stride (`1 -> 3 -> 5`) degraded `Val y_1` (`0.6406 -> 0.6384 -> 0.6351`) and `Test y_1` (`0.7162 -> 0.6761 -> 0.6903`) by losing exact blockage-onset frame timing.

### Root Cause 2: Discarding 64-Beam mmWave Structure & Cross-Scenario RF Scale Shift (`0.1727` to `1.0798`)
- Every blockage scenario `s17–s29` (`896,627` rows) genuinely contains **64-beam mmWave vectors** (`unit1/mmWave_data/*.txt`), plus scenario-specific blanked/NaN edge beams (`8–12` NaN beams in `s24, s25, s27, s28` at indices `53–61`).
- Baseline `POWER_FEATS` collapsed 64 beams into 14 global statistics whose raw power scale shifted **6.2x across deployments** (`s17 pwr_max_mean=0.1727`, `s20=0.1985`, `s21=0.2639`, `s25=0.3176`, vs `s24=0.7343`, `s26=1.0211`, `s28=1.0244`, `s29=1.0634`, `s27=1.0798`). Replacing 14 unnormalized stats with strictly causal relative log attenuation over all 64 beams doubled `ALL11` Power-only `Val y_1` (`0.1561 -> 0.3213`) and `Test y_1` (`0.1779 -> 0.3197`).

### Root Cause 3: Zero-Motion Static GPS acting as Scenario-ID Shortcut
- In ALL 11 blockage scenarios (`s17–s29`), `gps_dx_std = 0.0`, `gps_dy_std = 0.0`, and `u2_lat_std = 0.0` (stationary Tx/Rx links). Only non-blockage beam scenarios (`s9, s31–s34`) have moving vehicles (`gps_dist_span = 6.09–98.78 m`).
- Within `s21` and `s24`, `gps_gru_s0` yielded exact random chance (`ROC-AUC = 0.5000`); combined `0.5989` came solely from encoding static scenario prevalence (`8.47%` in `s21` vs `3.89%` in `s24`). Zeroing static GPS on `MM6` improved `Val y_1` (`0.6377 -> 0.6506`, Experiment 4A).

### Root Cause 4: Cross-Scenario Frame Cadence Shift (`5.0 Hz` to `12.05 Hz`) vs Per-Frame Velocities
- Sampling cadence varies **2.4x across scenarios**: `s17, s18` run at `12.05 Hz` (`dt=0.083 s`), `s19, s24–s29` at `9.01 Hz` (`dt=0.111 s`), `s20` (Val) at `6.02 Hz` (`dt=0.166 s`), and `s21` (Test) at `5.00 Hz` (`dt=0.200 s`).
- Both `extract_real_vision_features.py` (`trk_center_vx`, `vis_flow_center`) and `engineer_and_select_features.py` (`pow_d3`, `yolo_center_area_rate`) computed frame-difference deltas without dividing by `dt_s`, distorting velocities `2x` between Train (`s17/25`) and Val/Test (`s20/21`).

### Root Cause 5: Severe DeepSORT Track Loss in Camera Pre-Blockage Windows
- Pre-blockage audit (`blocked == 0 & y_1 == 1`) on existing vision pickles showed missed YOLO detections in `14.31%` (`s17`) to `39.57%` (`s25`) of frames and **missing active DeepSORT tracks in `68.35%–82.39%`** of pre-blockage frames (`s20=82.39%`, `s25=79.69%`, `s24=78.66%`, `s28=70.97%`, `s21=68.35%`).
- Live comparison on `1,200` `s20` frames proved `YOLOv8n imgsz=416 conf=0.25 + DeepSORT` captured only `0.1846` active tracks (`0.0462` velocity) in pre-1s windows, whereas switching to `ByteTrack (conf=0.15)` raised active track rate to **`0.9846`** (`5.3x`) and velocity availability to **`0.8462`** (`18.3x`).

### Root Cause 6: Modality Availability & 2D LiDAR SCR Density Shifts + Class Imbalance
- Modality availability shifts across splits (`cam_ok=100%` on `MM6` vs `0%` on `s18,19,26,27,29`; `lid_ok=0%` on `s17–21` vs `100%` on `s24–29`).
- In 2D LiDAR BEV/Polar cache, `SCR` moving-clutter density varies `7–16x` across scenarios (`s24 polar_ch1_scrdens_mean = 0.2742` vs `s27 = 0.0341`, `s29 = 0.0170`), explaining why `PolarCNN2DLidar` collapsed on `s24` (`0.0862`) while spatial `BEV CNN-GRU` stayed balanced (`s24=0.7528, s27=0.7616`).
- Future-horizon positive rates vary 4x across horizons (`y_0.5 ~2.1–2.9%`, `exact_pw ~33–47`; `y_1 ~4.7–6.3%`, `exact_pw ~15–20`; `y_2 ~9.2–12.3%`, `exact_pw ~7–10`), while `trainer.py` capped all horizons at `<= 20.0`.
