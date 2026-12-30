# SLAM & Platform Motion Validation Report

**Module Paths:** [visual_odometry.py](../src/geosense/geometry/visual_odometry.py), [slam.py](../src/geosense/geometry/slam.py), [validate_calibration_and_slam.py](../scripts/validate_calibration_and_slam.py)  
**Validation Results:** [calibration_reconstruction_slam_results.json](../results/real_data/geometry_slam/calibration_reconstruction_slam_results.json)  
**Status Summary:** **Implemented & Benchmarked (`VisualOdometry` + ATE/RPE)** | **Stationarity Empirically Verified on Real DeepSense Sensing Unit (`unit1`)** | **External `ORB-SLAM3` Binary Not Installed**

---

## 1. Real DeepSense 6G Platform Motion Audit

Direct inspection across all `33` raw ZIP archives ([MODALITY_COVERAGE_MATRIX.csv](MODALITY_COVERAGE_MATRIX.csv)) established:
- **`unit1` (Camera / 2D LiDAR / 3D LiDAR / Radar / BS):** Has **`0.0 m` GPS span** in every GPS-equipped scenario (`s01–09`, `s13–15`, `s17–29`, `s31–34`).
- On `scenario32` specifically: `unit1` GPS position std = **`0.0 m`**, median image background pixel displacement between consecutive frames = **`1.20 px`**, while `unit2` (moving TX vehicle) travels a **`1,127.56 m`** cumulative path across its episodes.
- **Architectural Consequence (Phase 7 Compliance):** Stationary infrastructure sensors do **not** undergo camera ego-motion, so SLAM pose graph optimization is **not** forced onto static `unit1` feeds (avoiding zero-baseline Essential matrix degeneracy). Instead, moving targets (`unit2` & blockers) are tracked in a fixed sensor world frame.

---

## 2. Moving-Platform Visual Odometry (`VisualOdometry`) Benchmark

Upgraded [visual_odometry.py](../src/geosense/geometry/visual_odometry.py) with keyframe parallax selection (`keyframe_min_px`), tracking-loss counters, sparse triangulation, and Umeyama-aligned **ATE/RPE evaluation (`compute_ate_rpe`)**. Tested on a `25`-frame calibrated moving-camera sequence (`6.026 m` ground-truth trajectory):
- **Keyframes Selected:** `25 / 25` (`tracking_losses = 0`, `7,864` triangulated map points)
- **ATE RMSE:** **`0.7359 m`** (`mean = 0.6811 m`)
- **RPE RMSE (per-step):** **`0.4066 m`**
- **Final Endpoint Drift:** `1.0804 m` (`17.93%` of path under monocular chaining without external bundle adjustment / loop closure)

## 3. ORB-SLAM3 Status
`ORBSLAM3Adapter` (`geometry/slam.py`) remains a clean subprocess interface requiring a locally compiled ORB-SLAM3 C++ binary, ORB vocabulary, and calibrated `settings.yaml`, none of which exist in the Windows environment or raw DeepSense archives.
