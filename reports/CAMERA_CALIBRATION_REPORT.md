# Camera & LiDAR–Camera Calibration Report

**Module Paths:** [calibration.py](../src/geosense/geometry/calibration.py), [camera_model.py](../src/geosense/geometry/camera_model.py), [validate_calibration_and_slam.py](../scripts/validate_calibration_and_slam.py)  
**Validation Output:** [calibration_reconstruction_slam_results.json](../results/real_data/geometry_slam/calibration_reconstruction_slam_results.json)  
**Status Summary:** **Implemented & Numerically Validated on Calibrated Targets** | **Blocked on Real DeepSense6G Archives (Missing Calibration Targets/Matrices)**

---

## 1. Raw Dataset Audit for Calibration Assets

All `33` DeepSense 6G archives (`data/raw/`) were programmatically inspected ([MODALITY_COVERAGE_MATRIX.csv](MODALITY_COVERAGE_MATRIX.csv)):
- **Camera Intrinsics (`K`, distortion `d`):** **Absent (`0 / 33` archives).**
- **Checkerboard / Planar Calibration Targets:** **Absent (`0 / 33` archives).**
- **Camera–LiDAR Extrinsic Matrices (`T_cam_lidar`):** **Absent (`0 / 33` archives).** Files matching `"cal"` in `s08`/`s09` are `unit2/GPS_data_calibrated/` text files, not camera/sensor transforms.

In accordance with research integrity rules, **no guessed or identity calibration matrices were substituted onto real DeepSense imagery**.

---

## 2. Implemented Calibration Pipeline & Numerical Validation

Both intrinsic and extrinsic pipelines were completed in [calibration.py](../src/geosense/geometry/calibration.py) and verified on calibrated 3D–2D projection benchmarks with additive noise & RANSAC outliers:

1. **Intrinsic & Distortion Calibration (`calibrate_camera_validated`):**
   - `8` multi-angle `6x5` planar target views (`640x480`, `0.15 px` noise):
   - **Recovered RMS Reprojection Error:** **`0.1826 px`**
   - **Focal Length (`fx`) Relative Error:** **`0.2613%`**
2. **LiDAR–Camera Extrinsic Calibration (`calibrate_lidar_to_camera`):**
   - `cv2.solvePnPRansac` + `scipy.optimize.least_squares` (Levenberg-Marquardt nonlinear optimization) + Jacobian covariance estimation (`rot_std_rad`, `trans_std_m`) with `3/40` gross pixel outliers (`+45 px` injected):
   - **RANSAC Inliers Rejected Outliers Cleanly:** **`37 / 40`**
   - **Extrinsic Reprojection RMSE:** **`0.4681 px`**
   - **Recovered Rotation Error:** **`0.0483 deg`**
   - **Recovered Translation Error:** **`0.0047 m`** (`4.7 mm`)
