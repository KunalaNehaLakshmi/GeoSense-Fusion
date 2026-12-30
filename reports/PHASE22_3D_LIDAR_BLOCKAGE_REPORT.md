# Phase 22 — 3D LiDAR Blockage & Auxiliary Perception Report

**Point-Cloud Module:** [lidar.py](../src/geosense/sensors/lidar.py) | **Architectures:** [sensor_encoders.py](../src/geosense/models/sensor_encoders.py)  
**Benchmark Script:** [phase22_radar_lidar3d_audit.py](../scripts/phase22_radar_lidar3d_audit.py) | **Summary JSON:** [phase22_radar_lidar3d_summary.json](../results/real_data/phase22/radar_lidar3d/phase22_radar_lidar3d_summary.json)

---

## 1. Component Milestone Matrix

| Component | Phase 22 Milestone Status | Scope & Dataset Reality |
|---|---|---|
| ASCII `.ply` point-cloud loading, filtering, voxel downsampling, RANSAC ground removal, PCA clustering & 4-ch BEV voxelization | `Unit tested` / `Real-data executed` | Verified across `s31–34` (`~18,189` raw pts/frame in `s32`) |
| `PointNet++`, `DGCNN`, `VoxelBEV CNN + GRU`, `PointTransformer` temporal models | `Evaluated on held-out data` *(Auxiliary Task Only)* | Episode-grouped `s31–34` (`N_tr=4,963, N_va=1,295, N_te=1,573`), checkpoints + predictions saved |
| **Supervised 3D LiDAR Blockage Prediction (`0.5 s / 1.0 s / 2.0 s`)** | **`Blocked by missing data`** | **Zero** 3D `.ply` archives contain `unit1_blockage` labels (`0 / 33` ZIPs overlap) |

---

## 2. Dataset Inspection: 3D LiDAR vs Blockage Label Disjointness

Programmatic audit of all `33` DeepSense 6G archives ([PHASE22_SCENARIO_MODALITY_MATRIX.csv](PHASE22_SCENARIO_MODALITY_MATRIX.csv)) establishes:
- **3D Point-Cloud (`.ply`) Scenarios (`4` total, `18,667` rows):** `s31` (`7,012`), `s32` (`3,235`), `s33` (`3,981`), `s34` (`4,439`). None contain `unit1_blockage` labels; they provide `unit1_beam`, `unit1_max_pwr`, and moving-vehicle `unit2_loc` GPS targets.
- **Explicit Blockage Scenarios (`12` unique, `906,454` rows):** `s16–21` (Camera + Power + GPS) and `s24–29` (Camera + Power + GPS + **2D Polar LiDAR `.mat`**). None contain 3D `.ply` point clouds.

Therefore, **no supervised 3D LiDAR blockage sequence model or `0.5/1.0/2.0 s` blockage metric is claimed or fabricated**.

---

## 3. Auxiliary Task Only: PointNet++, DGCNN, VoxelBEV & PointTransformer (`8`-Sector `unit1_beam`, `s31–34`)

Trained deterministically (`seed=42`, episode-grouped unseen test recordings across `s31–34`, strictly auxiliary 8-sector beam classification — **NOT blockage**):

| Model | Params | Val Acc | Test Top-1 | Test Top-2 | Bal. Acc | `s31` / `s32` / `s33` / `s34` Top-1 | Checkpoint SHA256 |
|---|---:|---:|---:|---:|---:|---|---|
| **`lidar3d_pointnetpp_gru_beam8_ep`** | `53,544` | `0.3660` | **`0.4908`** | **`0.7038`** | **`0.2201`** | `0.2681 / 0.6189 / 0.5279 / 0.4664` | `a4c6a8e5...` |
| `lidar3d_dgcnn_gru_beam8_ep` | `49,192` | **`0.3668`** | `0.4901` | `0.6980` | `0.2195` | `0.2650 / 0.6189 / 0.5279 / 0.4664` | `5ebec235...` |
| `lidar3d_pointtransformer_gru_beam8_ep` | `93,256` | **`0.3668`** | `0.4895` | `0.6821` | `0.2193` | `0.2650 / 0.6167 / 0.5279 / 0.4664` | `5a9077aa...` |
| `lidar3d_voxel_bev_gru_beam8_ep` | `82,408` | `0.2757` | `0.1685` | `0.2924` | `0.1250` | `0.2650 / 0.0463 / 0.0539 / 0.4664` | `1d961d1d...` |

- Point-cloud hierarchical/graph/attention encoders (`PointNet++`, `DGCNN`, `PointTransformer`) all converge cleanly on `s31–34` unseen episodes to **`48.95%–49.08%` Top-1** and **`68.21%–70.38%` Top-2** (`3.9×` uniform `12.5%` Top-1 chance; balanced accuracy `0.22`), outperforming `VoxelBEV` at `lr=1.2e-3, 18 epochs`.
- All Phase 22 checkpoints and raw `.npz` test predictions are persisted under [results/real_data/phase22/radar_lidar3d/](../results/real_data/phase22/radar_lidar3d/).
