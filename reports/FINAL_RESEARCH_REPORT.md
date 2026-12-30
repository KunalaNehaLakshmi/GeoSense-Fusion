# GeoSense-Fusion: Final Master Research Report

**Project:** `GeoSense-Fusion` (`v0.4.1`) — Proactive mmWave Blockage Prediction Using Advanced Multimodal Sensor Fusion, 3D Geometric Perception & Temporal Deep Learning  
**Date:** `2026-11-27`  
**Workspace:** `.`  
**Hardware & Environment:** NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` VRAM, Driver `581.86`), `16 GB` RAM, Windows, Python `3.11.9`, PyTorch `2.11.0+cu128` (`CUDA 12.8`), Optuna `5.1.0`, Ultralytics `8.4.220`, OpenCV `5.1.0`, SciPy `1.17.1`, scikit-learn `1.9.1`.

---

## 1. Executive Summary & Scientific Contributions

Starting from the existing `GeoSense-Fusion` foundation, every solvable architectural, sensor-processing, feature-engineering, hyperparameter-optimization, and validation gap was implemented, executed, and documented strictly against **actual downloaded DeepSense 6G archives (`33` ZIPs, `209.90 GB` compressed)** without fabricating missing labels, calibration matrices, or unavailable sensor readings.

### Headline Quantitative Achievements on Unseen Real Test Scenarios
1. **Multimodal Optuna Champion (`UncertaintyMoEFusion + CNN-GRU + Causal V2 Features + Focal Gamma = 1.5 + Platt Calibration`):**
   - Evaluated **once on frozen unseen test scenarios (`Test = s21 + s24`, `3` seeds `0, 1, 2`)** after strict validation-only selection (`Train = s17 + s25`, `Val = s20 + s28`):
     - **`0.5 s` horizon:** **`0.7512 ± 0.0288` PR-AUC** / **`0.9453 ± 0.0046` ROC-AUC** (`s24` reaches `0.8952` PR-AUC, `0.9882` ROC-AUC).
     - **`1.0 s` horizon:** **`0.7105 ± 0.0082` PR-AUC** (`95% CI [0.7005, 0.7318]`) / **`0.8990 ± 0.0036` ROC-AUC** (`95% CI [0.8920, 0.9064]`) / **`0.0062` ECE** — outperforming prior `full_gated_gru` (`0.6825 ± 0.0242` PR-AUC, `0.8851 ± 0.0095` ROC-AUC) with **`3×` lower seed-to-seed variance**.
     - **`2.0 s` horizon:** **`0.5363 ± 0.0160` PR-AUC** / **`0.7504 ± 0.0161` ROC-AUC** (`+0.0359` over `full_gated_gru`).
   - **Camera-Failure Resilience (`drop_vision`):** Achieves **`0.2910` PR-AUC (`0.6633` ROC-AUC) @ 1.0 s**, more than **double** the prior `GatedFusion` baseline (`0.1203` PR-AUC).
2. **Spatial 2D LiDAR Breakthrough (`Test = s24 + s27`, 2D LiDAR Only):**
   - Replacing scalar 2D LiDAR summaries with Cartesian Bird's-Eye-View occupancy grids (`(2, 32, 32)`) + `2D CNN + GRU` (`lidar2d_bev_cnn_gru`) nearly doubled unseen-scenario `1.0 s` PR-AUC from `0.4065` -> **`0.7536` (`0.9044` ROC-AUC)** and hit **`0.8034` PR-AUC (`0.9711` ROC-AUC) @ 0.5 s** with zero camera or RF inputs.
3. **Simulated Proactive Handoff (`517` Real Test Events, `77.472 s` Reactive Outage):**
   - Optuna Champion (`cost_tuned`, `val_thr=0.65`) achieves **`81.14%` outage reduction** (`14.610 s` proactive outage, `442/517` successes = `85.49%`, **`0` late triggers**, `2.42 FA/min`); `champion_reliability_hysteresis` lowers false alarms further to **`2.36 FA/min`** (`79.94%` reduction), versus RF `power_threshold_rule` (`62.30%` reduction, `335` late triggers, `6.31 FA/min`).
4. **Camera Tracking & Feature Selection Gains:**
   - `ByteTracker` improved track continuity **`3.0×`** (`2.67 -> 8.12` frames/ID at `559 FPS`, `187.5 MB` VRAM vs `YOLOv8n+DeepSORT`).
   - Causal V2 features + validation permutation selection lifted HistGB `Val y_1` PR-AUC from `0.3458` -> `0.3996` (`V2`) -> `0.5192` (`Top-30`), and improved `Gated+GRU` neural validation Mean PR-AUC from `0.5434 -> 0.5682`.
5. **Real 3D LiDAR (`.ply`) & 4-Antenna Radar (`.npy` / `.mat`) Pipelines Executed & Trained (`s09, s31–s34`):**
   - Upgraded with MTI + 2D CA-CFAR + Bartlett/Capon AoA beamforming (`radar.py`), RANSAC ground segmentation + voxel downsampling + PCA 3D clusters + BEV voxelization (`lidar.py`), and `6` 3D LiDAR + `6` Radar deep models (`PointNet++`, `DGCNN`, `PointTransformer`, `VoxelBEV-CNN`, `Radar-2DCNN`, `Radar-TCN`, `Radar-Transformer`).
   - On episode-grouped unseen recordings across `s31–34`, `lidar3d_voxel_beam8` reached **`48.76%` Top-1 / `65.42%` Top-2** and `radar_cnn_gru_beam8` reached **`35.22%` Top-1 / `52.00%` Top-2** 8-sector beam classification (`2.8×–3.9×` above `12.5%` random), while exposing physical orientation shift across distinct intersections (`10.27%` cross-scenario).

---

## 2. Full Report Index & Honest Status Matrix

All `18` structured deliverables under `reports/` have been generated and populated with directly verified metrics:

1. [MASTER_PROJECT_AUDIT.md](MASTER_PROJECT_AUDIT.md) — Codebase verification & gap diagnosis
2. [MASTER_DATASET_AUDIT.md](MASTER_DATASET_AUDIT.md) — Audit of all `33` DeepSense 6G ZIP archives (`906,454` blockage rows + `51,840` auxiliary rows)
3. [MODALITY_COVERAGE_MATRIX.csv](MODALITY_COVERAGE_MATRIX.csv) — Machine-readable sensor/platform/cadence/label matrix across all `33` archives
4. [IMPLEMENTATION_STATUS_MATRIX.csv](IMPLEMENTATION_STATUS_MATRIX.csv) — Component-by-component distinction between *Implemented*, *Unit tested*, *Real-data executed*, *Trained*, *Evaluated*, and *Research validated*
5. [RADAR_IMPLEMENTATION_REPORT.md](RADAR_IMPLEMENTATION_REPORT.md) — MTI, CA-CFAR, Bartlett/Capon AoA, CNN/TCN/Transformer/PointNet models (`s09, s31–34`)
6. [LIDAR_2D_IMPLEMENTATION_REPORT.md](LIDAR_2D_IMPLEMENTATION_REPORT.md) — Polar, Point2D & Cartesian BEV CNN/TCN/GRU benchmark (`s24–29`)
7. [LIDAR_3D_IMPLEMENTATION_REPORT.md](LIDAR_3D_IMPLEMENTATION_REPORT.md) — RANSAC ground segmentation, voxel BEV, PointNet++/DGCNN/PointTransformer (`s31–34`)
8. [CAMERA_CALIBRATION_REPORT.md](CAMERA_CALIBRATION_REPORT.md) — Intrinsic/extrinsic LM optimization (`0.1826 px` / `0.0483 deg`) & exact dataset calibration gap
9. [RECONSTRUCTION_REPORT.md](RECONSTRUCTION_REPORT.md) — Two-view SfM (`0.3959 px` RMSE) & real `s21`/`s32` epipolar verification (`0.0–0.27 px` Sampson error)
10. [SLAM_VALIDATION_REPORT.md](SLAM_VALIDATION_REPORT.md) — Stationary `unit1` BS empirical proof (`0.0 m` span) + moving `VisualOdometry` (`ATE RMSE = 0.7359 m`)
11. [FEATURE_ENGINEERING_REPORT.md](FEATURE_ENGINEERING_REPORT.md) — `YOLOv8n/s + ByteTrack` ablation + V2 causal feature importance (`Top-30` PR-AUC `+0.1734` on Val)
12. [HYPERPARAMETER_OPTIMIZATION_REPORT.md](HYPERPARAMETER_OPTIMIZATION_REPORT.md) — Iterations A–F, Optuna 16-trial study (`MoE + CNN-GRU + Focal 1.5 + Platt`), SSL rejection
13. [MODEL_COMPARISON_REPORT.md](MODEL_COMPARISON_REPORT.md) — Full cross-architecture & multi-horizon comparison tables
14. [ABLATION_REPORT.md](ABLATION_REPORT.md) — Modality-subset & test-time sensor dropout comparisons
15. [ROBUSTNESS_REPORT.md](ROBUSTNESS_REPORT.md) — Multi-seed stability, 95% bootstrap CIs & Gaussian noise/dropout stress tests
16. [HANDOFF_SIMULATION_REPORT.md](HANDOFF_SIMULATION_REPORT.md) — 6-policy event-level outage simulator results (`81.14%` peak reduction)
17. [NOTEBOOK_EXECUTION_REPORT.md](NOTEBOOK_EXECUTION_REPORT.md) — Clean execution logs for all `12 / 12` notebooks
18. [FINAL_RESEARCH_REPORT.md](FINAL_RESEARCH_REPORT.md) *(this document)*

---

## 3. Explicit Remaining Dataset & External Blockers

1. **No Supervised Radar / 3D-LiDAR Blockage Dataset:** Explicit `unit1_blockage` labels exist only in `s16–21` & `s24–29` (which lack 3D `.ply` LiDAR and Radar IQ), while `s09` & `s31–34` contain Radar & 3D LiDAR with beam/GPS labels only. No fake blockage correspondence was fabricated.
2. **No Camera Intrinsics or LiDAR-Camera Extrinsics (`0 / 33` ZIPs):** Notebooks `05` and `06` remain gated (`H = None`, `T_lidar_camera = None`) until surveyed landmarks or calibration targets are collected.
3. **Stationary Sensing Units (`unit1` GPS Span `= 0.0 m`) & Absent ORB-SLAM3 Binary:** SLAM is inappropriate for static BS cameras and no external `ORB-SLAM3` binary is installed; `VisualOdometry` (`ATE = 0.7359 m`) & stationarity verification are reported instead.
4. **0.1 s Prediction Horizon Unsupported on Real Cadences (`5.88–9.01 Hz`):** `0.5 s, 1.0 s, 2.0 s` horizons are physically supported; `0.1 s` is invalid on `s20–29`.
5. **Simulated Handoff vs Real RF Testbed:** Outage reduction (`81.14%`) is a discrete-time simulation over real DeepSense blockage traces, not an over-the-air 60 GHz physical handoff measurement.

---

## 4. Verification Status

- **Automated Test Suite (`.\.venv\Scripts\python.exe -m pytest -q`):** **`73 passed, 5 warnings in 32.43s`** (`0` failures; includes regression coverage for CUDA `ByteTensor` RNG checkpoint restore, `GatedFusion` fp16 AMP stability, `adapters`, `radar`, `lidar`, `lidar2d`, `ByteTracker`, `CrossAttention`/`UncertaintyMoE`/`Late`/`TCN`, calibration/reconstruction/VO, and real-data integration).
- **Notebooks (`scripts\execute_all_notebooks.py`):** **`12 / 12` passed** cleanly on kernel `geosense-fusion`, saved under `results/real_data/executed_notebooks/`.
