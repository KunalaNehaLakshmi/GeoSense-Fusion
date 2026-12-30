# 3D Reconstruction & Epipolar Geometry Report

**Module Paths:** [reconstruction.py](../src/geosense/geometry/reconstruction.py), [primitives.py](../src/geosense/geometry/primitives.py), [validate_calibration_and_slam.py](../scripts/validate_calibration_and_slam.py)  
**Validation Results:** [calibration_reconstruction_slam_results.json](../results/real_data/geometry_slam/calibration_reconstruction_slam_results.json)  
**Status Summary:** **Two-View SfM Unit Tested on Synthetic Views** | **Static-Camera Stationarity Verified (`unit1`; Prior 0 px Epipolar Claim Relabeled Vacuous)** | **Metric World 3D Projection Blocked by Missing `K` and `T_cam_lidar`**

---

## 1. Reconstruction & Epipolar Pipeline Implemented

Upgraded [src/geosense/geometry/reconstruction.py](../src/geosense/geometry/reconstruction.py):
- **Feature Matching (`match_features`):** Symmetric Lowe-ratio SIFT (`L2`) and ORB (`Hamming`) correspondence matching.
- **Epipolar Geometry (`estimate_epipolar`, `sampson_epipolar_errors`):** RANSAC Fundamental Matrix estimation with pixel-space Sampson error evaluation.
- **Calibrated Two-View SfM (`reconstruct_two_view`):** Lens undistortion -> RANSAC Essential Matrix -> `cv2.recoverPose` -> DLT triangulation (`triangulate_dlt`) -> positive-depth filtering -> dual-view reprojection RMSE & first-order baseline depth uncertainty ($\sigma_z \approx z^2 / (f \cdot b) \cdot \sigma_{px}$).

---

## 2. Numerical Validation Results

### A. Calibrated Two-View Benchmark
- **Matched Features / Valid 3D Triangulated Points:** `194` points
- **Two-View Reprojection RMSE:** **`0.3959 px`**
- **Estimated Mean Depth Uncertainty:** **`0.9721 m`** (`baseline=0.4 m`)

### B. Real DeepSense 6G Static-Camera Stationarity Check (`s21` & `s32`, `960x540`; Epipolar Residual Retracted as Vacuous)
Because `unit1` cameras are stationary (`baseline = 0`) and uncalibrated, two-view epipolar triangulation is ill-posed and near-`0 px` Sampson error on static frames is vacuous. Background ORB displacement checks (`t_0` vs `t_5`) confirm static camera mounting only:
- **Scenario 21 (`960x540`):** `452` ORB matches, median pixel displacement **`1.44 px`**, `50.88%` background points `< 1.5 px`.
- **Scenario 32 (`960x540`):** `746` ORB matches, median pixel displacement **`1.20 px`**, `65.42%` static background `< 1.5 px`.

### C. Remaining Blocker
Real LiDAR-to-camera overlay & metric 3D object localization from monocular pixels require surveyed intrinsics `K` and extrinsics `T_cam_lidar`, which are absent from DeepSense 6G archives (`notebook 06_3d_reconstruction.ipynb` remains explicitly gated at `K_camera = None, T_lidar_camera = None`).
