# Phase 22 — Camera Calibration & 3D Geometry Report

**Verification Script:** [phase22_geometry_slam_closure.py](../scripts/phase22_geometry_slam_closure.py)  
**Geometry Modules:** [calibration.py](../src/geosense/geometry/calibration.py), [reconstruction.py](../src/geosense/geometry/reconstruction.py), [primitives.py](../src/geosense/geometry/primitives.py)  
**Results JSON:** [phase22_geometry_slam_summary.json](../results/real_data/phase22/geometry_slam/phase22_geometry_slam_summary.json)

---

## 1. Component Milestone Matrix

| Component / Capability | Phase 22 Milestone Status | Data Provenance |
|---|---|---|
| Raw `33`-ZIP calibration discovery & provenance audit | `Independently reproduced` | Real `33` ZIP archives (`data/raw/`) |
| Camera intrinsic calibration solver & LM extrinsic PnP optimizer | `Unit tested` | Synthetic calibration target unit fixtures (`SYNTHETIC_UNIT_FIXTURE`) |
| Calibrated two-view SfM (Essential matrix + `recoverPose` + DLT triangulation) | `Unit tested` | Synthetic textured stereo views (`SYNTHETIC_UNIT_FIXTURE`) |
| Static-camera ORB displacement stationarity check (`s21, s24, s32`; epipolar Sampson `0 px` is vacuous on 0-baseline static mounts) | `Stationarity check only (vacuous epipolar removed)` | Real DeepSense `unit1` RGB (`960x540`) |
| Calibrated real DeepSense LiDAR-to-camera projection & metric 3D obstacle localization | **`Blocked by missing data`** | Blocked: `0 / 33` ZIPs contain `K`, distortion, checkerboards, or `T_cam_lidar` |

---

## 2. Raw Dataset Calibration Provenance Audit (`33 / 33` ZIPs)

Programmatic inspection of every member filename inside all `33` DeepSense 6G archives verified:
- **Camera Intrinsic Matrices (`K`) & Lens Distortion (`d`):** **`0 / 33` archives.**
- **Checkerboard / Planar Calibration Targets:** **`0 / 33` archives.**
- **Camera-to-LiDAR Rigid Extrinsic Transforms (`T_cam_lidar`):** **`0 / 33` archives.**

Because genuine camera calibration and extrinsic transforms are completely absent from the downloaded DeepSense 6G distribution, **no fabricated or hardcoded calibration matrices are applied to real DeepSense frames** (`05_camera_geometry.ipynb` remains gated at `H = None`, and `06_3d_reconstruction.ipynb` remains gated at `T_lidar_camera = None, K_camera = None`).

---

## 3. Separated Reprojection & Metric 3D Validation Results

### A. Calibrated Numerical Solvers (`SYNTHETIC_UNIT_FIXTURE` — Independent Synthetic Ground Truth)

Measured in [phase22_geometry_slam_closure.py](../scripts/phase22_geometry_slam_closure.py) against known ground truth (`K_gt = [[520,0,320],[0,520,240],[0,0,1]]`, `12.0 deg` rotation, `[0.35, -0.25, 0.45] m` translation):
- **Intrinsic & Distortion Recovery (`calibrate_camera_validated`, `8` multi-angle `6x5` views, `0.15 px` noise):**
  - Training RMS reprojection error: **`0.1826 px`**
  - Focal length (`fx`) relative error vs `K_gt`: **`0.2613%`**
- **LiDAR-Camera Extrinsics (`calibrate_lidar_to_camera`, `40` 3D–2D pairs, `0.35 px` noise + `3` `+45 px` outliers):**
  - RANSAC inliers retained: **`37 / 40`** (all 3 gross outliers rejected)
  - Calibration fit reprojection RMSE: **`0.4681 px`**
  - **Held-out independent `30`-point 3D-to-2D reprojection RMSE:** **`0.0982 px`**
  - **Metric 3D rotation error:** **`0.0483 deg`**
  - **Metric 3D translation error:** **`0.0047 m`** (`4.7 mm`)
- **Calibrated Two-View SfM (`reconstruct_two_view`, known `0.4 m` baseline):**
  - Triangulated `183` positive-depth 3D points with **`0.2587 px`** dual-view reprojection RMSE and **`1.2731 m`** mean first-order depth uncertainty.

### B. Static-Camera Displacement Check (`REAL_DEEPSENSE_UNFILTERED_CAMERA` — Epipolar Claim Retracted as Vacuous)

On real `960x540` `unit1` sequential frames (`t_0` vs `t_5`), background ORB pixel displacements confirm stationary mounting (`50.88%–97.58%` `< 1.5 px`), **not** calibrated 3D geometry. Because `unit1` has zero camera baseline (`p2 ~= p1`), any skew-symmetric `F` produces `0.0000 px` Sampson residual trivially; that prior epipolar residual claim is retracted as vacuous:
- **`s21` (`unit1`):** `452` ORB matches, median pixel displacement **`1.44 px`**, `50.88%` static background (`< 1.5 px`).
- **`s24` (`unit1`):** `2,194` ORB matches, median pixel displacement **`0.00 px`**, `97.58%` static background (`< 1.5 px`).
- **`s32` (`unit1`):** `746` ORB matches, median pixel displacement **`1.20 px`**, `65.42%` static background (`< 1.5 px`).

**Scientific Conclusion:** Metric 2D-to-3D geometric fusion between DeepSense cameras and LiDAR remains physically **`Blocked by missing data`** until target intrinsics `K` and rigid extrinsics `T_cam_lidar` are physically surveyed.
