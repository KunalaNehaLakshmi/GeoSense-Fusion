# 3D LiDAR Perception & Learning Report

**Module Paths:** [lidar.py](../src/geosense/sensors/lidar.py), [sensor_encoders.py](../src/geosense/models/sensor_encoders.py), [run_radar_and_lidar3d_pipeline.py](../scripts/run_radar_and_lidar3d_pipeline.py)  
**Datasets Verified:** Real DeepSense 6G Scenarios `31–34` (`.ply` ASCII `XYZI`, `~18k` raw points/frame; `8,153` contiguous frames cached across `s31–s34`)  
**Status Summary:** **Implemented** | **Unit Tested** | **Real-Data Executed** | **Trained & Evaluated on Auxiliary Tasks** | **Blocked for Supervised Blockage Prediction (No 3D LiDAR Blockage Dataset)**

---

## 1. Point-Cloud Processing Upgrades Implemented

Upgraded [src/geosense/sensors/lidar.py](../src/geosense/sensors/lidar.py):
1. **Voxel Downsampling (`voxel_downsample`):** Deterministic 3D spatial voxel grid hashing (`voxel_size=0.35 m`).
2. **Statistical Outlier Removal (`remove_statistical_outliers`):** kNN mean-distance threshold pruning isolated returns.
3. **RANSAC Ground-Plane Segmentation (`segment_ground_ransac`):** Fits horizontal ground planes (`|nz| > 0.85`), separating road surface (`35.7%–48.6%` of points across `s31–34`) from elevated obstacles.
4. **3D Euclidean Object Proposals (`cluster_points`):** Extracts 3D centroid, `(dx, dy, dz)` bounding extent, PCA orientation (`yaw_rad`), point density, and range.
5. **4-Channel BEV Voxel Tensor (`voxel_bev_tensor`):** Encodes `(4, 48, 48)` pillars `[log_density, max_height, mean_height, mean_intensity]` for fast spatial CNN processing.

---

## 2. 3D LiDAR Model Comparison (Real `s31–34` Data)

### A. Cross-Scenario Holdout (`Train=[s31, s33]` -> `Val=[s34]` -> `Test=[s32]`)
Results from [radar_lidar3d_results.json](../results/real_data/radar_lidar3d/radar_lidar3d_results.json):

| Model | Params | Time (s) | Test Range MAE (m) | Test XY Err (m) | Test $R^2$ |
|---|---:|---:|---:|---:|---:|
| `lidar3d_cluster_feats_gru` | `30,019` | `14.11` | `10.892` | `18.487` | `-0.3758` |
| `lidar3d_pointnet_gru` | `29,635` | `18.02` | `10.215` | `35.509` | `-0.1779` |
| `lidar3d_pointnetpp_gru` | `53,219` | `56.52` | `12.977` | `29.876` | `-0.9807` |
| `lidar3d_dgcnn_gru` | `48,867` | `56.82` | `10.096` | `19.070` | `-0.1427` |
| **`lidar3d_voxel_bev_cnn_gru`** | `82,083` | `66.27` | **`9.335`** | **`13.633`** | **`-0.0123`** |
| `lidar3d_point_transformer_gru` | `92,931` | `77.69` | `10.402` | `42.429` | `-0.2137` |
| `lidar3d_voxel_bev_beam8_cls` | `82,408` | `61.96` | — | — | `10.27%` Top-1 (`Val=34.02%`) |

### B. Episode-Grouped Disjoint Evaluation (`Same Roadside Orientations`, [episode_split_diagnostics.json](../results/real_data/radar_lidar3d/episode_split_diagnostics.json))
- **`lidar3d_voxel_beam8` achieves `48.76%` Top-1 and `65.42%` Top-2 8-sector mmWave beam classification (`3.9×` above random `12.5%`)**, demonstrating that `VoxelBEVCNNEncoder + GRU` learns genuine 3D physical azimuth/corridor structure when sensor mounting orientation is consistent, whereas rotated cross-scenario deployments (`s31/33` vs `s32`) require extrinsic frame alignment.
- **Self-Supervised Radar–3D LiDAR Alignment (`InfoNCE`):** Pretrained on `3,928` frames (`s31+s33`) and evaluated on `1,966` (`s32`); cross-modal retrieval over 512 unseen scenes was near random (`0.002` Top-1 / `0.0137` Top-5) and frozen linear probe range MAE was `9.954 m`, reflecting scene orientation mismatch and ambient multi-vehicle clutter.

---

## 3. Exact Blocker for Supervised 3D LiDAR Blockage Prediction
No archive in `data/raw/` ships `3D .ply` point clouds together with `unit1_blockage` labels (`s31–34` contain beam/power/GPS labels only). No fake correspondence between `s32` and blockage scenarios was constructed.
