# GeoSense-Fusion — Implementation & Verification Status

Legend: **Verified** (path cited) · **Verified Negative** (implemented & benchmarked lower) · **Blocked / Gated**

## Real DeepSense6G Pipeline (Phase 26 Complete)

| Claim / Component | Status | Evidence / Path & Notes |
|---|---|---|
| Raw 33-ZIP parsing, `s22==s21` removal, `s9/31-34` auxiliary isolation | **Verified** | `src/geosense/data/real_dataset.py`, `results/real_data/phase26/phase6_7_8/scenario_eligibility_matrix.csv` |
| Phase 0–1 Baseline reproduction (`0.0000` diff on 7 prior models), onset lag (`-0.111 s` on `s24-29`), learning curve & session shortcut fix | **Verified** | `results/real_data/phase26/p0_p1_audit.json`, `reports/FIX_PHASE_0.md`, `reports/PHASE26_LABEL_TIMING_AUDIT.md`, `reports/PHASE26_ROOT_CAUSE_REPORT.md` |
| Full `yolov8s @ 416` detection extraction (`556,627` frames) + DeepSORT/ByteTrack comparison (`ds20`, `ds25`, `bt20`) | **Verified** | `scripts/phase26_extract_detections.py`, `results/real_data/phase26/object_cache/extraction_meta.json`, `reports/PHASE26_TRACKER_DETECTION_REPORT.md` |
| Image-space 2D LOS corridor priors (`configs/link_annotations.yaml`) + `27` object / `20` frame causal trajectory features | **Verified** (image-space prior only) | `src/geosense/data/los_geometry.py`, `reports/PHASE26_CAMERA_SCENE_ANNOTATIONS/`, `reports/PHASE26_LOS_GEOMETRY_DESIGN.md` |
| 7 Trajectory Architectures, `T=10/27/45` history sweep, `p26_geom_fusion_p4_ens3` (`Test y_1 = 0.7381`, `+0.0361` CI vs P22 `s0`) | **Summary Verified / Raw JSON Missing** | `src/geosense/models/trajectory_models.py`, local/gitignored `checkpoints/phase26/ms_7_geom_multi_obj_fusion_T27_s{0..2}.pt`, `reports/PHASE26_MODEL_COMPARISON.csv` *(raw `p4_champion_final_eval.json` missing from audited workspaces)* |
| One-shot MM6 Held-Out `[18, 29]` (`1,303` events): `p26_geom_fusion_p4_ens3` `y_1=0.7174` (`y_2=0.5603`), `p11_2_cam_traj_only_ens3` `y_1=0.7223` (`OutRed=85.21%`) | **Verified (`p11_2`/`p11_7`) / Summary Only (`p26_geom`)** | `results/real_data/phase26/phase9_to_12/phase9_to_12_results.json`, local/gitignored `checkpoints/phase26/`, `reports/PHASE26_CROSS_SCENARIO_REPORT.md` *(note: `s18`/`s29` are in historical `all_11_scenarios_sensor.train`)* |
| Dwell hysteresis (`k=1..3`), Loss/Calibration (`ECE <= 0.011`), 7-subset ladder & sensor/feature perturbation ablations | **Verified** | `scripts/phase26_phase9_to_12_suite.py`, `reports/PHASE26_CALIBRATION_AND_IMBALANCE_REPORT.md`, `reports/PHASE26_ABLATION_AND_ROBUSTNESS_REPORT.md` |
| End-to-End Pixel CNNs (`EffNet-B0`, `ResNet-18`) on RGB crops (`0.10–0.30` Test `y_1`) | **Verified Negative** | `scripts/phase26_phase5_end2end_cnn.py`, `reports/PHASE26_END_TO_END_VISION_REPORT.md` |
| Power-64 causal denoising (`0.3521` vs `0.3516`) & 2D-LiDAR added corridor scalars (`0.4455` vs `0.6659`) | **Verified Negative** | `src/geosense/data/phase26_power_lidar.py`, `reports/PHASE26_POWER_OPTIMIZATION_REPORT.md`, `reports/PHASE26_LIDAR_FUSION_REPORT.md` |
| Full Pytest suite (`101 passed` including Phase 26 causality/metric/model tests) | **Verified** | `tests/test_los_geometry.py`, `tests/test_trajectory_models.py`, `tests/test_phase26_regressions.py` |
| Real DeepSense6G metric camera intrinsics / `T_cam_lidar` (`05_camera_geometry.ipynb`, `06_3d_reconstruction.ipynb`) | **Blocked / Gated (missing calibration)** | `0 / 33` ZIPs contain intrinsics or extrinsics; notebooks explicitly gated and unverified on real data |
| Handoff controller RF hardware execution | **Simulation-Only** | Discrete causal event simulator in `src/geosense/evaluation/blockage_metrics.py`; not live hardware testing |

## Synthetic Pipeline Components

| Component | Status | Evidence |
|---|---|---|
| Camera model, PnP, epipolar/RANSAC, DLT, VO, DeepSORT, EKF, LOS, MRF, Selective SSM, Handoff Simulator | **Verified** | `results/SYNTHETIC_BENCHMARK.md`, `results/real_data/executed_notebooks/11_end_to_end_synthetic.ipynb`, unit tests in `tests/` |
