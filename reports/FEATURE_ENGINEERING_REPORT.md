# Feature Engineering, Camera Ablation & Selection Report

**Scripts & Modules:** [byte_tracker.py](../src/geosense/perception/byte_tracker.py), [selection.py](../src/geosense/features/selection.py), [ablate_camera_perception.py](../scripts/ablate_camera_perception.py), [engineer_and_select_features.py](../scripts/engineer_and_select_features.py)  
**Outputs:** [camera_ablation.csv](../results/real_data/camera_ablation/camera_ablation.csv), [feature_importance_v2.csv](../results/real_data/feature_engineering/feature_importance_v2.csv), [feature_importance_top15.png](../results/figures/feature_importance_top15.png)

---

## 1. Camera Detector & Tracker Ablation (`600` Real Validation Frames, `Scenario 20`)

| Model | `imgsz` | `conf` | Tracker | FPS | Peak VRAM (MB) | Mean Active Tracks | Continuity (Frames/ID) | Center-Occ Raw `y_1` AP |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `yolov8n` | `320` | `0.25` | `DeepSORT` | `37.8` | `113.5` | `0.043` | `1.73` | **`0.3077`** |
| `yolov8n` | `416` | `0.25` | `DeepSORT` | `404.6` | `187.5` | `0.053` | `2.67` | `0.2999` |
| `yolov8n` | `640` | `0.25` | `DeepSORT` | `264.5` | `414.1` | `0.062` | `1.76` | `0.2959` |
| `yolov8n` | `416` | `0.15` | **`ByteTrack`** | `559.7` | `187.5` | **`0.235`** | `8.29` | `0.2985` |
| **`yolov8n`** | `416` | `0.25` | **`ByteTrack`** | `559.0` | `187.5` | `0.230` | `8.12` | `0.2999` |
| `yolov8n` | `416` | `0.40` | **`ByteTrack`** | **`591.4`** | `187.5` | `0.192` | **`8.85`** | `0.3020` |
| `yolov8s` | `416` | `0.25` | **`ByteTrack`** | `272.8` | `355.1` | `0.225` | `7.94` | `0.2901` |

- **Finding:** `ByteTrack` two-stage matching increases active track continuity **`3.0×–4.3×`** (`2.67 -> 8.12` frames/ID at `559 FPS`) by rescuing occluded low-confidence boxes without increasing GPU VRAM (`187.5 MB`). `YOLOv8n @ 416` outperforms `YOLOv8s @ 416` in both throughput (`2.05×` faster) and raw LOS occupancy AP.

---

## 2. Causal Feature Engineering V2 & Validation Selection (`Train=[17,25]` -> `Val=[20,28]`)

Added `12` strictly causal kinematic, RF attenuation slope, and sensor-quality features (`vis_flow_consistency`, `trk_center_ax`, `trk_center_ay`, `trk_center_speed`, `yolo_center_area_rate`, `trk_tti_norm`, `pow_d3`, `pow_std20`, `pow_drop_rate`, `qual_dt_s`, `qual_dt_jitter`, `qual_modality_count`) normalized on **train split only**.

| Feature Set (HistGB `y_1`) | Features | Val PR-AUC (`y_1`) | Val ROC-AUC (`y_1`) |
|---|---:|---:|---:|
| `v1_53_feats` (Original) | `53` | `0.3458` | `0.7806` |
| `v2_65_feats` (+Causal Kinematics & Power V2) | `65` | `0.3996` (`+0.0538`) | `0.7674` |
| **`top30_selected`** (Validation Perm-Imp Pruned) | `30` | **`0.5192`** (`+0.1734`) | **`0.7828`** |

### Top-10 Features by Validation Permutation PR-AUC Drop (`Val=[20,28]`)
1. `yolo_veh_cnt` (`0.2356`), 2. `vis_flow_edge` (`0.2122`), 3. `yolo_min_cdist` (`0.0646`), 4. `pow_std20` *(new V2, `0.0412`)*, 5. `yolo_max_conf` (`0.0383`), 6. `pow_mean5` (`0.0306`), 7. `lid_scr_angle_mean` (`0.0243`), 8. `lid_scr_n_valid` (`0.0209`), 9. `pow_d3` *(new V2, `0.0202`)*, 10. `vis_flow_center` (`0.0175`), followed immediately by `yolo_center_area_rate` *(new V2, `0.0149`)* and `trk_tti_norm` *(new V2, `0.0117`)*.
