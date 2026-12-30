# GeoSense-Fusion — Dataset & Derived Feature Guide (`data/README.md`)

> **Important:** Raw DeepSense6G archives, extracted RGB images, videos, radar recordings, LiDAR point clouds, large derived feature caches, unapproved model checkpoints, and dataset-dependent normalization statistics (`norm_stats*.json`, `los_norm_stats.json`) are **NOT included** in this repository (kept local via `.gitignore`). Only lightweight split manifest metadata (`data/splits/real_data/**/split_manifest.json`) is tracked.

---

## 1. Dataset Source & Attribution

- **Source:** **DeepSense6G** real-world multi-modal sensing and wireless communication dataset (Arizona State University Wireless Intelligence Lab, <https://www.deepsense6g.net/>).
- **Access:** Requires free account registration and acceptance of DeepSense6G terms via the official web portal.
- **Exclusion of Duplicate & Auxiliary Scenarios:**
  - `scenario22.zip` is a byte-identical CSV duplicate of `scenario21.zip` and is permanently excluded (`excluded_duplicate_scenarios: {22: 21}` in `configs/real_data.yaml`).
  - `s9, s31–s34` contain radar / 3D LiDAR beam-prediction data with **zero blockage labels** and are isolated from blockage prediction experiments.
  - `Scenario 30` (`Scenario30_v2.zip` / radar blockage challenge) is login-gated upstream and was not present on disk.

---

## 2. Redistribution Permissions Status

- **Status:** **UNVERIFIED — Kept Local.**
- No local DeepSense6G license or redistribution agreement granting public redistribution of raw archives, camera-frame montages, or derived `.pkl`/`.npz` caches was found in either audited local workspace.
- **Action Taken:** All raw data, derived camera-frame `.jpg` montages/overlays (`36.07 MB`), `reports/sample_index.csv` (`100.67 MB`), and DeepSense6G-derived `.pkl`/`.npz` feature datasets remain **excluded from the Git publication tree**. Users must download authorized archives directly from `deepsense6g.net` and run the extraction scripts locally.

---

## 3. Scenario Coverage & Splits

### Explicit Blockage-Labelled Scenarios (`12` unique)

| Scenario | Rows | Modalities | Split Roles (`configs/real_data.yaml`) |
|---|---:|---|---|
| `s16` | 9,827 | RGB + Power (no timestamps) | Auxiliary / excluded from temporal horizons |
| `s17` | 70,000 | RGB (`yolov8s`) + Power + GPS | MM6 Train · ALL11 Train |
| `s18` | 120,000 | RGB (`yolov8s`) + Power + GPS | **MM6 Held-Out** (Day) · ALL11 Train *(historical)* |
| `s19` | 160,000 | Power + GPS (legacy RGB unextracted) | ALL11 Train |
| `s20` | 64,254 | RGB (`yolov8s`) + Power + GPS | MM6 Val · ALL11 Val |
| `s21` | 20,000 | RGB (`yolov8s`) + Power + GPS | MM6 Test · ALL11 Test |
| `s24` | 40,000 | RGB (`yolov8s`) + Power + GPS + 2D LiDAR | MM6 Test · ALL11 Test · LiDAR2D Test |
| `s25` | 78,549 | RGB (`yolov8s`) + Power + GPS + 2D LiDAR | MM6 Train · ALL11 Train · LiDAR2D Train |
| `s26` | 80,000 | Power + GPS + 2D LiDAR | ALL11 Train · LiDAR2D Train |
| `s27` | 100,000 | Power + GPS + 2D LiDAR | ALL11 Test · LiDAR2D Test |
| `s28` | 63,824 | RGB (`yolov8s`) + Power + GPS + 2D LiDAR | MM6 Val · ALL11 Val · LiDAR2D Val |
| `s29` | 100,000 | RGB (`yolov8s`) + Power + GPS + 2D LiDAR | **MM6 Held-Out** (Night) · ALL11 Train *(historical)* |

### Configured Split Definitions

- **`multimodal_6_scenarios` / `multimodal_6_scenarios_v2` (MM6):** train `[17, 25]`, val `[20, 28]`, test `[21, 24]`.
- **Phase 26 MM6 Held-Out Scenarios:** `[18, 29]` (`1,303` events, `213,777` `y_1` frames). **Note:** `[18, 29]` are held out from MM6 training only; they are part of `all_11_scenarios_sensor.train`.
- **`all_11_scenarios_sensor` (ALL11):** train `[17, 18, 19, 25, 26, 29]`, val `[20, 28]`, test `[21, 24, 27]`.
- **No Metric 3D Calibration:** `0 / 33` archives contain intrinsics `K` or extrinsics `T_cam_lidar`. Corridor priors in `configs/link_annotations.yaml` are normalized 2D image-space `[0, 1]^2` polygons derived solely from Train/Val episodes.

### Tracked Metadata Files in This Repository

- `data/splits/real_data/all_11_scenarios_sensor/split_manifest.json` (`4.9 KB`)
- `data/splits/real_data/multimodal_6_scenarios/split_manifest.json` (`4.4 KB`)

### Local / Gitignored Normalization Statistics, Checkpoints & Sample-Level Audits (Not Committed)

- `data/splits/real_data/all_11_scenarios_sensor/norm_stats.json` (`4.8 KB`) — train-fitted dataset statistics
- `data/splits/real_data/multimodal_6_scenarios/norm_stats.json` (`4.8 KB`) — train-fitted dataset statistics
- `data/splits/real_data/multimodal_6_scenarios_v2/norm_stats_v2.json` (`6.0 KB`) — train-fitted dataset statistics
- `checkpoints/phase26/` — 15 Phase 26 `.pt` checkpoints (`6.74 MB`) + `los_norm_stats.json` (`1.2 KB`)
- `results/real_data/phase0/detector_audit_sample_500.json` (`134.7 KB`) — sample-level DeepSense6G frame paths/indices
- `results/real_data/phase0/hand_labels_200.json` (`53.9 KB`) — sample-level DeepSense6G frame paths/indices
- Publication JSON sanitization: embedded `los_norm_stats` was stripped from `results/real_data/phase26/phase2_3_4/phase2_3_4_results.json` and embedded `norm_v2_summary` was stripped from `results/real_data/phase24/phase24_diagnostics.json` (originals preserved outside this publication copy; all evaluation metrics unchanged).

---

## 4. Extracted Feature Definitions & Formats

| Feature Group | Format / Location (Local) | Schema Summary |
|---|---|---|
| Per-object causal trajectory (`OBJ_FEAT_COLS`, `27` dims) | `src/geosense/data/los_geometry.py` (computed from `dets_yolov8s_*.npz` + tracker) | `present`, `gx`, `gy`, `cx`, `cy`, `w`, `h`, `area`, `conf`, `is_person`, `is_vehicle`, `track_age_norm`, `vel_valid`, `vx`, `vy`, `speed`, `ax`, `dist_to_link_seg`, `signed_dx_link`, `dist_to_corridor`, `v_toward_link`, `tti_valid`, `inv_tti`, `time_in_corridor`, `pred_cross_y`, `vel_uncertainty`, `geom_risk_proxy` |
| Frame-level LOS summary (`LOS_FRAME_COLS`, `20` dims) | `src/geosense/data/los_geometry.py` | Object/corridor/approaching counts, min distances, max closing speed/`inv_tti`/risk, platoon pairs, opposing approach, person-vehicle coexistence, velocity uncertainty, dwell estimate, occupancy area, nearest-object attributes |
| Object detections (`yolov8s @ 416`, `conf=0.2`) | `data/cache/yolov8s/dets_yolov8s_s{17,18,20,21,24,25,28,29}.npz` | Compact numerical detection arrays (`~2.76 MB` total across 8 scenarios) |
| Object tracks (`ds20`, `ds25`, `bt20`) | `results/real_data/phase26/object_cache/tracks_*_s{17,20,21,24,25,28}.npz` | Numerical tracker trajectories (`~21.12 MB` total across 18 files) |
| 64-beam mmWave power cache | `data/cache/power64/s{17..29}_pwr64.npz` | Raw 64-beam received-power arrays (`~225.7 MB` total) + causal `POWER_FEATS` / `POWER_V2` (`.ffill()` only — no `.bfill()`) |
| 2D LiDAR features | `data/features/real_data/lidar2d_cache/s{24..29}_lidar2d.npz` | Processed 2D LiDAR scans/BEV summaries (`~44.5 MB` total) |
| Vision frame features | `data/features/real_data/vision_s{16,17,20,21,24,25,28}.pkl` | Causal motion/context features (`~35.7 MB`; `vis_brightness`, `vis_contrast`, `vis_sharpness` excluded in `VISION_V2_NOBCS` to remove session shortcuts) |
| Auxiliary radar / 3D LiDAR (no blockage labels) | `data/features/real_data/radar_lidar3d/s{09,31..34}_cache.npz` | Auxiliary beam-prediction caches (`~335.1 MB`) |
| Labels & temporal episodes | `data/processed/real_data/scenario*_episodes.pkl`, `data/splits/real_data/*/*_episodes.pkl` | `y_0.5`, `y_1`, `y_2` (`raw > 0 -> 1`, `raw == 0 -> 0`, `raw < 0 -> NaN`; `0.1 s` excluded due to `0.111–0.200 s` cadence) |

---

## 5. Local Dataset Generation Procedure

After downloading authorized DeepSense6G ZIP archives into `data/raw/` (e.g., `scenario16.zip`..`scenario29.zip`):

```powershell
# 1. Validate raw ZIPs and build sample index (generates reports/sample_index.csv locally)
python scripts/validate_and_index_real_data.py

# 2. Build interim tables, episode splits, and normalization stats
python scripts/build_real_datasets.py

# 3. Extract causal RF/vision/LiDAR engineered features
python scripts/engineer_and_select_features.py

# 4. Extract 64-beam power cache (required for Phase 24-26 power experiments)
python scripts/phase24_extract_power64.py

# 5. Extract yolov8s @ 416 detection caches (add --include-holdout only post-freeze)
python scripts/phase26_extract_detections.py --scenarios 17 20 21 24 25 28
python scripts/phase26_extract_detections.py --include-holdout
```

---

## 6. Inventory of Local Data Present in Source Data Workspace (Not Copied)

| Directory | Contents | Approx. Size | Why Excluded from Publication Copy |
|---|---|---:|---|
| `data/raw/` | 33 DeepSense6G ZIPs (+ `.gitkeep`) | ~209.9 GB | Raw copyrighted dataset archives |
| `data/extracted/` | Extracted RGB images, LiDAR `.mat`, radar IQ, CSVs | Large (skipped recursion) | Raw sensor recordings |
| `data/interim/real_data/` | `scenario*.pkl` + stats JSON | ~415 MB | Regenerable derived tables; permission unverified |
| `data/features/real_data/` | `vision_s*.pkl`, `lidar2d_cache/`, `radar_lidar3d/` | ~415 MB | Derived DeepSense6G features; permission unverified |
| `data/cache/` | `power64/*.npz` (`225.7 MB`), `yolov8s/*.npz` (`2.8 MB`) | ~228.5 MB | Derived DeepSense6G caches; permission unverified |
| `data/processed/real_data/` | `scenario*_episodes.pkl`, `notebook_real_sample.csv` | >500 MB (`s19` `107.6 MB` > GitHub limit) | Derived processed datasets; permission unverified |
| `data/splits/real_data/*.pkl` | `train/val/test_episodes.pkl` bundles | ~751 MB (`all11 train` `313.4 MB` > GitHub limit) | Derived split pickles; permission unverified |

### Missing Artifacts
- `results/real_data/phase26/phase2_3_4/p4_champion_final_eval.json` is **not present** in either audited local workspace.
- No raw DeepSense6G license/terms text file exists in either folder.
