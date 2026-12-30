# Phase 22 — SLAM & Platform-Motion Closure Report

**SLAM & VO Modules:** [visual_odometry.py](../src/geosense/geometry/visual_odometry.py), [slam.py](../src/geosense/geometry/slam.py)  
**Benchmark Script:** [phase22_geometry_slam_closure.py](../scripts/phase22_geometry_slam_closure.py)  
**Results JSON:** [phase22_geometry_slam_summary.json](../results/real_data/phase22/geometry_slam/phase22_geometry_slam_summary.json)

---

## 1. Component Milestone Matrix

| Component | Phase 22 Milestone Status | Scope & Notes |
|---|---|---|
| Stationary vs Moving `unit1` Platform Classification (`33 / 33` ZIPs) | `Independently reproduced` | Verified `unit1_gps_span_m == 0.0 m` across all GPS-equipped DeepSense scenarios |
| `VisualOdometry` (ORB tracking, Essential pose, keyframe parallax, DLT triangulation) | `Unit tested` | Closed-loop & monotonic synthetic trajectories |
| `PoseGraphSLAM` (VO + keyframe descriptor loop closure + nonlinear pose-graph BA) | `Unit tested` | Implemented in `visual_odometry.py`; reduces ATE RMSE by `39.7%` and final drift by `72.5%` on loop paths |
| External `ORB-SLAM3` C++ binary execution on real sequences | **`Not implemented`** / **`Blocked by missing data`** | Binary absent (`installed: false`) AND all `unit1` DeepSense cameras are stationary without intrinsics `K` |

---

## 2. Stationary vs Moving Camera Audit Across All 33 DeepSense Scenarios

Direct GPS-span measurement across all `33` ZIP archives confirms:
- **Every GPS-equipped `unit1` sensor rig (`26` scenarios: `s01–09`, `s13–15`, `s17–29` including drone `s23`, and `s31–34`) has `unit1_gps_span_m = 0.0 m`.**
- The remaining `7` archives (`s06` missing timestamps, `s10–12`, `s16`) lack `unit1` GPS (`unit1_gps_span_m = null`) and also show fixed roadside infrastructure camera mounts.
- Static background fraction (`< 1.5 px` inter-frame displacement) reaches `97.58%` (`s24`), `65.42%` (`s32`), and `50.88%` (`s21`) even with active traffic/moving targets (`unit2` vehicle motion `54.5–85.1 m` in `s31–34`).

**Architectural Policy Enforced:** Full monocular SLAM is **physically ill-posed on stationary roadside cameras** (zero translational baseline causes degenerate Essential matrices). Consequently, DeepSense blockage prediction uses static-frame 2D/BEV dynamic obstacle tracking rather than running SLAM on `unit1`.

---

## 3. Moving-Camera Upgrade: `VisualOdometry` vs `PoseGraphSLAM` (`Loop Closure + Pose-Graph BA`)

To close the Phase 21 gap where `VisualOdometry` lacked loop closure and bundle-adjustment/pose-graph optimization, `PoseGraphSLAM` (`src/geosense/geometry/visual_odometry.py`) adds:
1. Keyframe descriptor database with revisit verification (`median_disp < 8 px` zero-translation revisit anchor or RANSAC Essential loop edge transformed via `kf_rotations[j]`).
2. `scipy.optimize.least_squares(..., method="trf")` pose-graph optimization minimizing odometry displacement residuals jointly with weighted loop-closure constraints.

### Closed-Loop Moving-Camera Benchmark (`27` frames, `6.5972 m` closed loop, `SYNTHETIC_CLOSED_LOOP_BENCHMARK`)

| Pipeline Stage | Tracking Losses | Map Points | Loop Edges | Opt. Cost (`Init -> Final`) | ATE RMSE (`m`) | ATE Mean (`m`) | RPE RMSE (`m`) | Final Endpoint Drift (`m`, `% Path`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`VisualOdometry` only** | `0` | — | `0` | — | `0.7118` | `0.6290` | `0.3596` | `1.4499 m` (`21.98%`) |
| `PoseGraphSLAM` (before BA) | `0` | `7,410` | `11` | `73.477 -> 0.331` | `0.7118` | `0.6290` | **`0.3596`** | `1.4499 m` (`21.98%`) |
| **`PoseGraphSLAM` (after Loop + BA)** | `0` | `7,410` | `11` | `73.477 -> 0.331` | **`0.4294`** *(-39.7%)* | **`0.4150`** | `0.4878` | **`0.3994 m`** *(-72.5%, `6.05%`)* |

---

## 4. `ORB-SLAM3` Dependency & Execution Status

`check_orbslam3_availability()` (`src/geosense/geometry/slam.py`) checks PATH for `ORB_SLAM3`, `mono_kitti`, and `rgbd_tum` -> **`installed: false` (`None` found)**. External `ORB-SLAM3` execution requires compiling `ORB-SLAM3` (C++), `ORBvoc.txt`, `Pangolin`, `OpenCV`, `Eigen3`, `DBoW2`, `g2o`, and camera-calibrated `settings.yaml`, plus a genuine moving monocular sequence with calibrated intrinsics. None of these exist in the current Windows environment or raw DeepSense dataset (`ORBSLAM3Adapter` remains validated as a subprocess interface only).
