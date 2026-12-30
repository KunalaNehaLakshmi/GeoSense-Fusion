# Phase 26 2D LiDAR & Camera+LiDAR+Power Fusion Report (`PHASE26_LIDAR_FUSION_REPORT.md`)

**Sources:** `../src/geosense/data/phase26_power_lidar.py`, `../results/real_data/phase26/phase6_7_8/phase7_lidar_fusion_results.json`, and `PHASE26_MODEL_COMPARISON.csv`.

---

## 1. 2D LiDAR Only (`Train [25] -> Val [28] -> Test [24, 27]`): Spatial BEV vs Added Corridor Motion Scalars

We compared `p26_corridor_res_bev_ref` (Phase 25 2-channel BEV + corridor CNN-GRU architecture, `3` seeds) against `p26_lidar_temp_corridor` (adding causal delta-BEV motion & corridor occupancy rate features, `3` seeds):

| Model | Seed 0 Val/Test `y_1` | Seed 1 Val/Test `y_1` | Seed 2 Val/Test `y_1` | 3-Seed Mean Test `y_1` | Test `y_0.5 / y_2` (Seed 1) |
|---|---|---|---|---|---|
| **`p26_corridor_res_bev_ref`** | `0.5204 / 0.6559` | `0.5205 / 0.6943` | `0.4403 / 0.6474` | **`0.6659 ± 0.0204`** | `0.6613 / 0.5228` |
| `p26_lidar_temp_corridor` | `0.5170 / 0.4786` | `0.4189 / 0.4699` | `0.3272 / 0.3881` | `0.4455 ± 0.0408` | `0.3528 / 0.4310` |

- **Paired Block-Bootstrap (`p26_corridor_res_bev_ref` minus `p26_lidar_temp_corridor`):**
  - Validation `y_1`: **`+0.0682` (`95% CI [+0.0151, +0.1330]`, `excludes_zero = true`)**
  - Test `y_1`: **`+0.2178` (`95% CI [+0.1780, +0.2622]`, `excludes_zero = true`)**
- **Diagnosis:** With only **`1` single training scenario (`s25`)**, concatenating 17 extra scalar LiDAR range-rate and occupancy features caused immediate overfitting to `s25`'s street geometry, hurting both Validation (`s28`) and Test (`s24, s27`). The original spatial BEV + corridor grid already encodes range geometry compactly without scenario memorization.

---

## 2. Sparse `LOS_FRAME_COLS`-Only Camera + LiDAR Fusion vs Rich Vision Fusion

We tested whether `CamLidarPowerFusionNet` fed *only* the sparse 20-column `LOS_FRAME_COLS` (without `VISION_V2_NOBCS` optical flow or per-object trajectory encoding) suffices on 2D-LiDAR scenes (`25 -> 28 -> 24`, `3` seeds) and `mm6` (`17+25 -> 20+28 -> 21+24`, `3` seeds):

| Fusion Experiment | Seed 0 Test `y_1` | Seed 1 Test `y_1` | Seed 2 Test `y_1` | Why It Underperformed |
|---|---:|---:|---:|---|
| `lidar_cam_only_25_28_24` | 0.2370 | 0.3148 | 0.2765 | Missing `VISION_V2_NOBCS` optical flow & BEV spatial grid; `95%` zero-track Night frames leave `LOS_FRAME_COLS` mostly zero |
| `mm6_cam_lid_pwr_17_25` | 0.2272 | 0.1852 | 0.1840 | Same bottleneck: sparse LOS summary scalars collapse when Night detector boxes drop out |
| **Compare: `p26_geom_fusion_p4_ens3`** | — | — | **0.7381** (ens3) | Retains per-object trajectories **plus** `VISION_V2_NOBCS` global cues + Power + LiDAR via modality-masked `GatedFusion` |

**Honest takeaway:** Adding LiDAR scalar proxies or stripping global optical-flow/motion features degrades accuracy (`0.24–0.32`). Real-world multimodal robustness requires preserving both per-object kinematics *and* dense scene motion (`VISION_V2_NOBCS`), which handles Night scenarios where detectors fire intermittently (`s24`, `s25`, `s29`).
