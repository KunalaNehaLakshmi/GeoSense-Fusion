# GeoSense-Fusion: Final Real-Data Integration & Execution Report

**Project:** `GeoSense-Fusion` (`v0.4.1`) — Proactive mmWave Blockage Prediction Using Multimodal Sensor Fusion and Temporal Deep Learning  
**Workspace:** `.`  
**Execution Date:** `2026-11-27`  
**Environment:** Windows 11 (`.venv`, Python `3.11.9`, Jupyter kernel `geosense-fusion`), PyTorch `2.11.0+cu128` (`CUDA 12.8`), NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` VRAM, Driver `581.86`), `16 GB` RAM, OpenCV `5.1.0`, pandas `3.1.1`, scikit-learn `1.9.1`, ultralytics `8.4.220`

---

## A. Project Audit Summary

A complete inspection of the existing codebase was recorded in [project_audit.md](project_audit.md) prior to modifying any source files.

1. **Reusable Existing Components Preserved Unchanged (Core Logic):**
   - **Data Utilities:** `src/geosense/data/labels.py` (`grouped_future_event_labels`), `splits.py`, `schema.py`, `synchronization.py`, `scenario_adapter.py`.
   - **Perception & Tracking:** `src/geosense/perception/detector.py` (`YOLODetector`), `optical_flow.py` (Farneback flow), `tracking.py` (`DeepSORTTracker`).
   - **Model Architectures:** `src/geosense/models/fusion_model.py` (`FusionTemporalModel`), `fusion.py` (`ConcatFusion`, `GatedFusion`, `MaskedTransformerFusion`), `temporal.py` (`GRUHead`, `CNNLSTMHead`, `SSMHead`), `gru.py` (`GRUBlockageClassifier`), `baselines.py` (`logistic_baseline`, `histogram_gradient_boosting`), `sensor_encoders.py` (`LiDARPointEncoder`, `RadarEncoder`).
   - **Evaluation & Handoff:** `src/geosense/decision/handoff.py` (`simulate_handoff`, `blockage_events`, `oracle_risk`), `evaluation/metrics.py` (`binary_metrics`), `evaluation/calibration.py` (`calibration_summary`).
2. **Existing Gaps Found During Audit:**
   - All prior training/evaluation (`scripts/run_end_to_end.py`, `experiments/benchmark.py`) ran exclusively on synthetic scenes (`data/processed/synthetic/v4.1.0/`, `artifacts/models/`). Real notebooks (`01`–`10`) had placeholder `CSV_PATH = None` / `IMAGE_DIR = None` variables.
   - Real DeepSense6G ZIP archives in `data/raw/` have heterogeneous modality coverage, no single scenario with all modalities + blockage labels, missing labels/NaN power files, and timestamp discontinuities within a single `seq_index`.
   - Pre-built `trainer.py` eagerly transferred the full training tensor block to GPU VRAM (`device`) and hardcoded synthetic label columns (`y_0.1`, `y_0.5`, `y_1`, `y_2`) and `T=8`.
   - Synthetic artifacts in `data/processed/synthetic/` and `artifacts/models/` were preserved untouched and strictly separated from all real-data outputs under `data/*/real_data/`, `checkpoints/real_data/`, and `results/real_data/`.

---

## B. Raw Dataset Inventory and Validation Findings

All `33` ZIP archives in `data/raw/` (`209.90 GB` compressed, `~246 GB` uncompressed) were audited without indiscriminate extraction ([raw_dataset_inventory.csv](raw_dataset_inventory.csv), [raw_dataset_audit.md](raw_dataset_audit.md)).

### 1. Safety & Integrity
- **Path Traversal Check:** `0` unsafe paths detected across all `33` archives.
- **ZIP Integrity (`zf.testzip()`):** Passed cleanly (`OK`) on all `16` archives `< 1.1 GB` (`Scenario1–5`, `scenario6_dev`, `scenario7_dev`, `scenario8`, `scenario10–16`, `scenario23_dev_w_resources`). Large archives (`17–22`, `24–29`, `9`, `31–34`) were CRC32-verified during streaming reads/extraction.

### 2. Scenario Grouping & Availability
Only **`13` archives** contain explicit blockage labels (`unit1_blockage`), and **`scenario22.zip` is an exact duplicate of `scenario21.zip`**:

| Scenario Group | Scenarios | Explicit Blockage Labels | Modalities Found in Raw Archives | Notes / Anomalies |
|---|---|---|---|---|
| Camera + Scalar Power | `16` | Yes (`0.0` / `1.0`) | RGB (`.jpg`), scalar 60 GHz power (`.txt`), `seq_index` | `9,827` rows across `150` sequences; **no GPS, no CSV timestamps** |
| Camera + 64-Beam Power + GPS | `17, 18, 19, 20, 21` (`22` dup) | Yes (`0` / `1`) | RGB (`.jpg`), 64-beam mmWave power (`.txt`), `unit1_loc`/`unit2_loc` GPS, `time_stamp[UTC]`, `seq_index` | **`scenario21 == scenario22`** (`df21.equals(df22) == True`, `57,569/60,002` identical CRCs; only `2,433` power CRCs differ) -> `scenario22` excluded; `scenario20` missing `6,583` label files in `seq_index=4` |
| Camera + 64-Beam Power + 2D LiDAR + GPS | `24, 25, 26, 27, 28, 29` | Yes (`0.0` clear, `>0` blocker code, `-1.0` unknown) | RGB (`.jpg`), 64-beam mmWave power (`.txt`), 2D polar LiDAR `.mat` (`460x2` range/angle), `LiDAR_SCR` `.mat` (`216x2`), GPS, `time_stamp[UTC]`, `seq_index=1` | **`scenario29.csv`** references `.npy` while ZIP contains `.mat`; `seq_index=1` has `102.25 s` (`s24`) and `150.00 s` (`s25`) gaps; `NaN` power vectors (`1,859` across `s24–29`) |
| Multimodal Sensing (No Blockage Label) | `9`, `31–34` | **No** (`unit1_beam_index` / `unit1_beam`) | RGB, 64-beam power, GPS (+ speed/alt in `31–34`), 2D LiDAR (`s9`) or **3D `.ply` LiDAR** (`s31–34`), **4-antenna Radar** `(4,256,128)` `.mat` (`s9`) or `(4,256,250)` `.npy` (`s31–34`) | `24,631` rows; real Radar & 3D LiDAR validated separately on `scenario32` without fabricating blockage labels |
| Beam / BBox / Drone (No Blockage Label) | `1–8`, `10–15`, `23` | **No** (`unit1_beam_index`) | RGB, 60 GHz power, bbox/GPS (plus 2D LiDAR in `s8`, drone kinematics in `s23`) | `27,209` rows |

### 3. Real Blockage Validation Summary (`12` Unique Blockage Scenarios)
Validated across `16–21` and `24–29` ([dataset_validation_report.md](dataset_validation_report.md), [sample_index.csv](sample_index.csv)):
- **Total Rows:** `906,454` | **Valid Rows:** `899,518` | **Invalid Rows:** `6,936`
  - `scenario20`: `6,583` missing `label_*.txt` files (`index >= 64255`)
  - `scenario27`: `347` rows with `-1.0` unknown/invalid labels
  - `scenario16`: `6` rows with `NaN` scalar power (`2` corrupt `.jpg` files discovered during vision extraction)
  - `scenario29`: `100,000` `.npy -> .mat` LiDAR paths deterministically resolved
  - `scenarios 24–29`: `1,859` `NaN` power files flagged via `pwr_valid = 0` (`s24: 410`, `s25: 277`, `s26: 359`, `s27: 329`, `s28: 172`, `s29: 312`)
- **Label Distribution (Valid Labels):** `873,583` clear (`97.12%`) vs. `25,941` blocked (`2.88%`) across **`184` contiguous episodes** (splitting `seq_index` whenever timestamp gaps exceed `2.0 s`).

---

## C. Code Modifications Made and Why

All changes preserved existing modules and synthetic pipelines while adapting loaders, fusion stability, and trainer scalability for real DeepSense6G data:

1. **Safe Extractor (`src/geosense/data/extractor.py` — new):**
   - `safe_extract_archive`: prevents ZIP slip/path traversal, avoids redundant extraction via `_extraction_manifest.json`, and verifies file counts cleanly.
2. **Real-Data Parser & Validator (`src/geosense/data/real_dataset.py` — new):**
   - `ScenarioSource`: supports both extracted directories and streaming ZIP reads (`test` / `train` without extracting `246 GB` upfront).
   - `assign_contiguous_episodes`: splits sequences into contiguous sub-episodes on gaps `dt > 2.0 s` before temporal windowing and horizon labeling so `future_event_labels` never crosses multi-minute recording gaps.
   - `parse_blockage_value`: preserves `0 -> 0`, `>0 -> 1` (multi-digit DeepSense blocker codes in `s24–29`), `<0 -> NaN`.
   - `summarize_power_vector` and `summarize_2d_lidar`: memory-safe extraction of beam power and polar 2D LiDAR features (`min_range_m`, `n_valid`, sector proximity, SCR moving object distance/count) plus `.npy -> .mat` fallback lookup for `scenario29`.
3. **Real Feature Builder & Leakage-Free Splits (`src/geosense/data/real_features.py`, `configs/real_data.yaml`, `scripts/build_real_datasets.py` — new):**
   - Maps real sensor modalities into the 5-modality tensor format (`vision`, `power`, `gps`, `lidar_2d`, `zero_pad_radar`) using **strict scenario-level holdout** and **train-split-only** z-score statistics (`avail == 1`).
4. **GPU Memory & Stability Fixes in Core Modules:**
   - `src/geosense/models/fusion.py`: Fixed `RuntimeError: value cannot be converted to type c10::Half without overflow` in `GatedFusion.forward()` under CUDA `fp16` AMP by performing `masked_fill(avail < 0.5, -1e9)` and `softmax` in `.float()`, then casting weights back to `tokens.dtype`.
   - `src/geosense/models/trainer.py`: Changed `_tensors()` to store mini-batch tensors on CPU (`_cpu_tensors`) and stream batches to CUDA per step (fitting comfortably inside 6 GB VRAM without holding full 1.2M+ window tensors on GPU), added configurable `label_cols` (for `[y_0.5, y_1, y_2]`), `use_amp`, `use_scheduler`, fixed `loss.detach()`, and exported TorchScript with dynamic `[y_0.5, y_1, y_2]` dimensions.
5. **Notebook Adaptation (`notebooks/00`–`11`, originals backed up in `notebooks/originals_backup/`):**
   - Updated kernelspecs to `geosense-fusion` and wired `01, 02, 03, 04, 08, 09, 10` to real DeepSense6G artifacts (`data/processed/real_data/notebook_real_sample.csv`, `data/extracted/scenario21`, `checkpoints/real_data/`). Kept `05` (`H=None`) and `06` (`T_lidar_camera=None`) explicitly gated where calibration matrices do not exist in raw archives.

---

## D. Notebook Execution Summary (`00` through `11`)

All `12` notebooks were executed from a fresh `geosense-fusion` kernel via `jupyter nbconvert --to notebook --execute`, saving executed copies in [executed_notebooks](../results/real_data/executed_notebooks):

| Notebook | Status | Scope / Data Used | Key Observed Output |
|---|---|---|---|
| `00_environment.ipynb` | Executed (OK) | `.venv` (`Python 3.11.9`, `CUDA 12.8`) | Verified RTX 4050 CUDA runtime |
| `01_dataset_audit.ipynb` | Executed (OK) | `data/raw/` & `data/extracted/` | Inventoried all 33 archives & extracted dirs |
| `02_eda_labels.ipynb` | Executed (OK) | `notebook_real_sample.csv` (`59,982` real rows from `s20, s21, s24`) | Verified positive rates across `y_0.5`, `y_1`, `y_2` |
| `03_baselines.ipynb` | Executed (OK) | Real DeepSense6G train/test split (`y_1`) | `PR-AUC = 0.5131`, `ROC-AUC = 0.7949`, `F1 = 0.1786` (`thr=0.5`) -> [notebook_baseline_metrics.json](../results/real_data/notebook_baseline_metrics.json) |
| `04_detection_tracking.ipynb` | Executed (OK) | Extracted real RGB frames (`data/extracted/scenario21/unit1/camera_data`) | Ran GPU YOLOv8n resumable detection & tracking cleanly |
| `05_camera_geometry.ipynb` | Executed (Gated) | `H = None` explicitly preserved | Sanity check only (no surveyed DeepSense homography shipped) |
| `06_3d_reconstruction.ipynb` | Executed (Gated) | `T_lidar_camera = None`, `K_camera = None` | Projection skipped honestly (no extrinsics/intrinsics in raw ZIPs) |
| `07_los_risk_features.ipynb` | Executed (OK) | `geometry/los.py` geometry unit check | Verified corridor distance/Fresnel primitives |
| `08_temporal_fusion.ipynb` | Executed (OK) | Real `episode_id`-grouped sequence windows on GPU | `PR-AUC = 0.5423`, `ROC-AUC = 0.8457`, `F1 = 0.5047` -> [notebook_gru_metrics.json](../results/real_data/notebook_gru_metrics.json) |
| `09_evaluation_handoff.ipynb` | Executed (OK) | Held-out test portion of `notebook_real_sample.csv` (`89` events) | `n_success=73`, `n_late=16`, `n_missed=0`, `outage_reduction_pct=65.74%` -> [notebook_handoff_metrics.json](../results/real_data/notebook_handoff_metrics.json) |
| `10_final_results.ipynb` | Executed (OK) | All `results/*metrics*.json` | Aggregated `36` metric entries (`37` CSV lines) -> [master_metrics.csv](../results/master_metrics.csv) |
| `11_end_to_end_synthetic.ipynb` | Executed (OK) | Isolated synthetic pipeline (`v4.1.0`) | Verified isolated synthetic benchmark backward-compatibility |

---

## E. Data Processing Results

### 1. Safe Archive Extraction (`data/extracted/`)
Extracted `4` representative archives (`0` extraction errors across `305,665` total files):
- `scenario16`: `29,482 / 29,482` files (`60.92 s`)
- `scenario21`: `60,003 / 60,003` files (`160.57 s`)
- `scenario24`: `200,003 / 200,003` files (`547.89 s`)
- `scenario32`: `16,177 / 16,177` files (`227.82 s`)

Remaining scenarios (`17–20`, `25–29`) were processed via streaming ZIP access without wasting disk footprint or duplicating extraction.

### 2. GPU Vision Feature Extraction (`scripts/extract_real_vision_features.py`)
Processed **`346,454` real RGB frames** across `7` scenarios using GPU YOLOv8n (`artifacts/yolo/yolov8n.pt`) + Farneback optical flow + `DeepSORTTracker` (reset strictly per episode), saved to `data/features/real_data/vision_s*.pkl`:
- `s16`: `9,827` frames (`59.7 FPS`, `164.6 s`, `2` corrupt `.jpg` images handled gracefully)
- `s17`: `70,000` frames (`77.1 FPS`, `907.5 s`, `0` corrupt)
- `s20`: `64,254` frames (`84.8 FPS`, `757.9 s`, `0` corrupt)
- `s21`: `20,000` frames (`29.9 FPS`, `669.7 s`, `0` corrupt)
- `s24`: `40,000` frames (`78.2 FPS`, `511.7 s`, `0` corrupt)
- `s25`: `78,549` frames (`61.0 FPS`, `1,287.3 s`, `0` corrupt)
- `s28`: `63,824` frames (`92.7 FPS`, `688.3 s`, `0` corrupt)

### 3. Real 3D LiDAR & Radar Validation (`scripts/validate_real_radar_lidar.py`)
Verified `sensors/lidar.py`, `sensors/radar.py`, `LiDARPointEncoder`, and `RadarEncoder` on `20` real samples from `scenario32` on CUDA ([scenario32_radar_lidar_validation.json](../results/real_data/scenario32_radar_lidar_validation.json)):
- **3D LiDAR (`.ply`):** mean `18,189.2` raw pts -> `18,122.25` filtered pts -> `14.6` clusters (`1024`-pt subsample), `LiDARPointEncoder` output `(20, 128)`, `finite=true`.
- **4-Antenna Radar (`.npy` `(4, 256, 250)`):** mean Range-Doppler peak `3.260`, `RadarEncoder` output `(20, 128)`, `finite=true`.

### 4. Leakage-Free Split Bundles ([data_splits_report.md](data_splits_report.md))

| Bundle | Split | Scenarios | Episodes | Total Rows | Valid Rows | Blocked (`1`) | 2D LiDAR Avail | Vision Avail | `y_0.5` Rate | `y_1` Rate | `y_2` Rate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`multimodal_6_scenarios`** | `train` | `[17, 25]` | `9` | `148,549` | `148,549` | `3,611` | `0.529` | `1.000` | `0.027` | `0.058` | `0.114` |
| | `val` | `[20, 28]` | `5` | `128,078` | `121,495` | `3,427` | `0.498` | `1.000` | `0.027` | `0.061` | `0.119` |
| | `test` | `[21, 24]` | `3` | `60,000` | `60,000` | `1,501` | `0.667` | `1.000` | `0.024` | `0.054` | `0.107` |
| **`all_11_scenarios_sensor`** | `train` | `[17,18,19,25,26,29]` | `25` | `608,549` | `608,549` | `16,604` | `0.425` | `0.244` | `0.029` | `0.063` | `0.123` |
| | `val` | `[20, 28]` | `5` | `128,078` | `121,495` | `3,427` | `0.498` | `1.000` | `0.027` | `0.061` | `0.119` |
| | `test` | `[21, 24, 27]` | `4` | `160,000` | `159,653` | `4,120` | `0.875` | `0.375` | `0.024` | `0.053` | `0.105` |

---

## F. Training Experiments Completed

Executed via `scripts/run_real_benchmark.py --bundles multimodal_6_scenarios all_11_scenarios_sensor --epochs 20 --batch-size 256 --seeds 0 1 2` on CUDA:

- **`multimodal_6_scenarios` (`58,454` evaluated test windows at `y_1`, `3,155` positives = `5.40%`):**
  - **8 Classical / Rule Baselines:** `majority_class`, `persistence_powdrop`, `logistic_{power,vision,multimodal}`, `histgb_{power,vision,multimodal}`.
  - **14 Neural Runs (seed 0 single/subset modalities + multi-seed fusion models across seeds 0, 1, 2):**
    - `power_gru` (`25,395` params, `6.67 s`), `vision_gru` (`25,779` params, `5.83 s`), `gps_gru` (`25,011` params, `5.31 s`), `lidar2d_gru` (`25,251` params, `3.49 s`), `vision_power_gru` (`28,947` params, `6.49 s`), `vision_power_gps_gru` (`31,731` params, `6.78 s`).
    - `full_concat_gru` (`34,755` params, `7.50–7.55 s/run`), `full_gated_gru` (`27,700` params, `136.41–172.80 s/run`), `full_transformer_gru` (`63,459` params, `239.14–295.12 s/run`), `full_transformer_cnnlstm` (`84,131` params, `251.86–307.71 s/run`), `full_transformer_ssm` (`78,003` params, `517.98–642.98 s/run`).
    - **`legacy_gru_y1`** (`GRUBlockageClassifier` single-horizon `y_1` compatibility run via `models/training.py`).
- **`all_11_scenarios_sensor` (`155,434` evaluated test windows at `y_1`, `8,288` positives = `5.33%`):**
  - `all11_power_gru_s0` (`25,395` params, `361.79 s`), `all11_sensor_concat_gru_s0` (`31,203` params, `252.64 s`), `all11_sensor_gated_gru_s0` (`26,500` params, `280.28 s`), `all11_sensor_transformer_gru_s0` (`62,211` params, `487.18 s`).

Every experiment saved `config.yaml`, `training_log.csv`, `best_model.pt`, `final_model.pt`, `metrics.json`, `evaluation_report.md`, and TorchScript exports under `results/real_data/<bundle>/<exp>/`.

---

## G. Evaluation Results (Unseen Test Scenarios)

### 1. Multi-Horizon Performance on `multimodal_6_scenarios` (Seed 0, `test = s21 + s24`)

| Model | `0.5 s` AP | `0.5 s` AUC | `1.0 s` AP | `1.0 s` AUC | `1.0 s` F1 | `1.0 s` ECE | `2.0 s` AP | `2.0 s` AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_majority_class` | `0.0244` | `0.5000` | `0.0540` | `0.5000` | `0.0000` | `0.0041` | `0.1069` | `0.5000` |
| `baseline_persistence_powdrop` | `0.1172` | `0.4819` | `0.0998` | `0.4701` | `0.0985` | `0.4692` | `0.1328` | `0.4718` |
| `baseline_logistic_power` | `0.0199` | `0.4164` | `0.0460` | `0.4113` | `0.1025` | `0.7828` | `0.0933` | `0.4125` |
| `baseline_histgb_power` | `0.1117` | `0.5743` | `0.0996` | `0.4950` | `0.0980` | `0.1282` | `0.1655` | `0.5541` |
| `baseline_logistic_vision` | `0.6113` | `0.9263` | `0.6267` | `0.8397` | `0.6692` | `0.2443` | `0.4855` | `0.7304` |
| `baseline_histgb_vision` | `0.7498` | `0.9453` | `0.6937` | `0.8632` | `0.7015` | `0.0117` | `0.5016` | `0.7104` |
| `baseline_logistic_multimodal` | `0.5793` | `0.8924` | `0.6150` | `0.8810` | `0.6282` | `0.0971` | `0.4497` | `0.7452` |
| `baseline_histgb_multimodal` | `0.7380` | `0.9375` | `0.6746` | `0.8523` | `0.5964` | `0.0518` | `0.4843` | `0.6973` |
| `power_gru` | `0.0181` | `0.3548` | `0.0457` | `0.4151` | `0.1024` | `0.0099` | `0.0971` | `0.4447` |
| `gps_gru` | `0.0314` | `0.5938` | `0.0698` | `0.5989` | `0.1024` | `0.0049` | `0.1381` | `0.6044` |
| `lidar2d_gru` (`s24` only) | `0.5397` | `0.8981` | `0.2845` | `0.8148` | `0.2896` | `0.0096` | `0.2213` | `0.6942` |
| `vision_gru` | `0.7491` | `0.9416` | `0.6922` | `0.8579` | **`0.7120`** | `0.0150` | **`0.5259`** | `0.7313` |
| `vision_power_gru` | `0.7035` | `0.9348` | `0.6852` | `0.8643` | `0.7083` | `0.0071` | `0.5224` | `0.7309` |
| `vision_power_gps_gru` | `0.7151` | `0.9222` | `0.6593` | `0.8450` | `0.6908` | `0.0101` | `0.5053` | `0.7105` |
| `full_concat_gru` | `0.7181` | `0.9371` | `0.6541` | `0.8807` | `0.6843` | `0.0323` | `0.4614` | `0.7161` |
| `full_gated_gru` | `0.7348` | `0.9323` | `0.6486` | `0.8737` | `0.6700` | `0.0299` | `0.4654` | **`0.7388`** |
| `full_transformer_gru` | `0.6611` | `0.9308` | `0.6352` | `0.8797` | `0.5230` | `0.0335` | `0.4749` | `0.7272` |
| `full_transformer_cnnlstm` | `0.6719` | `0.9211` | `0.6189` | `0.8777` | `0.5323` | `0.0371` | `0.4639` | `0.7210` |
| `full_transformer_ssm` | `0.6066` | `0.9330` | `0.6749` | `0.8791` | `0.6817` | `0.0115` | `0.5111` | `0.7185` |
| `legacy_gru_y1` (compat) | — | — | `0.6731` | `0.8717` | `0.6617` | `0.3791` | — | — |

### 2. Multi-Seed Stability (`seeds = 0, 1, 2` Mean ± Std on `multimodal_6_scenarios`)

| Architecture | `0.5 s` PR-AUC | `1.0 s` PR-AUC | `1.0 s` ROC-AUC | `1.0 s` F1 | `2.0 s` PR-AUC |
|---|---|---|---|---|---|
| `full_concat_gru` | `0.6936 ± 0.0435` | `0.6593 ± 0.0125` | **`0.8936 ± 0.0091`** | `0.6725 ± 0.0146` | `0.4952 ± 0.0248` |
| `full_gated_gru` | **`0.7320 ± 0.0087`** | **`0.6825 ± 0.0242`** | `0.8851 ± 0.0095` | **`0.6981 ± 0.0210`** | `0.5004 ± 0.0250` |
| `full_transformer_gru` | `0.6987 ± 0.0266` | `0.6786 ± 0.0307` | `0.8837 ± 0.0034` | `0.6500 ± 0.0898` | `0.5094 ± 0.0259` |
| `full_transformer_cnnlstm` | `0.6916 ± 0.0139` | `0.6675 ± 0.0358` | `0.8866 ± 0.0066` | `0.6260 ± 0.0665` | `0.4961 ± 0.0230` |
| `full_transformer_ssm` | `0.6612 ± 0.0485` | `0.6798 ± 0.0082` | `0.8901 ± 0.0092` | `0.6394 ± 0.0517` | **`0.5140 ± 0.0070`** |

On `all_11_scenarios_sensor` (missing vision on `train` scenarios `18, 19, 26, 29` and `test` scenario `27`), fusion of `power + gps + lidar_2d (+ partial vision)` dramatically outperforms `all11_power_gru`:
- **`all11_sensor_concat_gru`:** `y_0.5 AP = 0.5900 / AUC = 0.8963`, `y_1 AP = 0.5257 / AUC = 0.8384`, `y_2 AP = 0.4250 / AUC = 0.7396` (on `s27` without any vision features at all: `y_0.5 AP = 0.7632`, `y_1 AP = 0.6697` via 2D LiDAR + power + GPS, vs. `all11_power_gru` `y_0.5 AP = 0.2745`, `y_1 AP = 0.1745`).
- **`all11_sensor_gated_gru`:** `y_0.5 AP = 0.5649 / AUC = 0.9038`, `y_1 AP = 0.5010 / AUC = 0.8415`.
- **`all11_sensor_transformer_gru`:** `y_0.5 AP = 0.5300 / AUC = 0.8929`, `y_1 AP = 0.4760 / AUC = 0.8346`.

### 3. Proactive Handoff Simulation (`517` Unseen Test Blockage Events, `138.772` Minutes, Reactive Outage `77.472 s`)

| Policy (Cost-Tuned on Val) | Thr | Success / 517 | Late | Missed | False Alarms (`FA/min`) | Proactive Outage (s) | Outage Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reactive_baseline` | `0.50` | `0` (`0.00%`) | `0` | `517` | `0` (`0.00/min`) | `77.472` | `0.00%` |
| `power_drop_rule` | `0.75` | `168` (`32.50%`) | `335` | `14` | `876` (`6.31/min`) | `29.210` | `62.30%` |
| `power_gru` | `0.20` | `0` (`0.00%`) | `0` | `517` | `0` (`0.00/min`) | `77.472` | `0.00%` |
| **`vision_gru`** | `0.55` | `438` (`84.72%`) | `0` | `79` | `333` (`2.40/min`) | **`15.180`** | **`80.41%`** |
| `full_concat_gru` | `0.50` | `424` (`82.01%`) | `0` | `93` | **`318`** (`2.29/min`) | `17.091` | `77.94%` |
| `full_gated_gru` | `0.50` | `424` (`82.01%`) | `0` | `93` | `531` (`3.83/min`) | `19.260` | `75.14%` |
| `full_transformer_gru` | `0.50` | `430` (`83.17%`) | `0` | `87` | `1,261` (`9.09/min`) | `25.621` | `66.93%` |
| `full_transformer_ssm` | `0.50` | **`439`** (`84.91%`) | `0` | **`78`** | `626` (`4.51/min`) | `17.960` | `76.82%` |
| `oracle_upper_bound` | `0.50` | `515` (`99.61%`) | `0` | `2` | `0` (`0.00/min`) | `0.300` | `99.61%` |

Under the **`fa_budget_6_per_min`** policy (`budget_met_on_val=true`), `vision_gru` (`thr=0.38`) achieves `454/517` successes (`87.81%`), `4.26 FA/min`, and `80.17%` outage reduction, while `full_transformer_ssm` (`thr=0.32`) achieves `454/517` successes (`87.81%`), `7.15 FA/min`, and `75.00%` outage reduction. Notice `power_drop_rule` triggers primarily **after/at fade onset** (`335` late triggers out of `517` events).

Generated summary figures in `results/figures/`:
- [real_model_pr_auc_comparison.png](../results/figures/real_model_pr_auc_comparison.png)
- [real_pr_roc_curves_1s.png](../results/figures/real_pr_roc_curves_1s.png)
- [real_missing_modality_robustness.png](../results/figures/real_missing_modality_robustness.png)

---

## H. Ablation Results (`1.0 s` PR-AUC on `multimodal_6_scenarios` Test Set)

Missing-modality dropout evaluation (`drop_*` masks sensor tokens at test time while preserving remaining sensors):

| Model | All Present | Drop Vision | Drop Power | Drop GPS | Drop 2D LiDAR | Drop Vision + LiDAR |
|---|---:|---:|---:|---:|---:|---:|
| `full_concat_gru` | `0.6541` | `0.1534` | `0.6730` | `0.6572` | `0.6389` | `0.1227` |
| `full_gated_gru` | `0.6486` | `0.1203` | `0.6573` | `0.6460` | `0.6940` | `0.1268` |
| `full_transformer_gru` | `0.6352` | `0.1921` | `0.6418` | `0.6320` | `0.6809` | `0.1278` |
| `full_transformer_cnnlstm` | `0.6189` | **`0.2538`** | `0.6279` | `0.6125` | `0.6707` | `0.1450` |
| `full_transformer_ssm` | **`0.6749`** | `0.1486` | **`0.6781`** | **`0.6824`** | `0.6717` | `0.1110` |

Key findings:
1. **Vision dominates short/medium-term prediction (`0.5 s–1.0 s`):** dropping vision reduces `1.0 s` PR-AUC from `0.62–0.67` down to `0.12–0.25`.
2. **2D LiDAR adds geometric signal when calibrated/present (`s24`):** on `s24`, `full_concat_gru` improves `y_1` ROC-AUC from `0.8292` (`vision_gru`) to **`0.9038`**, and `full_transformer_ssm` reaches **`0.9174` ROC-AUC** (`0.6918` PR-AUC) at `1.0 s`.
3. **Resilience when Vision is absent in multi-scenario training:** when trained across all 11 scenarios (`all11_sensor_concat_gru`, where several scenarios have LiDAR + Power + GPS without Vision), `s27` achieves **`0.7632` AP @ `0.5 s`** and **`0.6697` AP / `0.8846` AUC @ `1.0 s`** from 2D LiDAR + RF power + GPS alone.

---

## I. Hardware & Runtime Performance

- **GPU Utilization (`RTX 4050`, `6,141 MiB` VRAM):**
  - YOLOv8n + Farneback flow + DeepSORT extraction processed `346,454` frames at `30–93 FPS` (`~83 min` cumulative wall time across 7 scenarios, streamed directly from extracted folders or compressed ZIPs without overflowing `16 GB` RAM).
  - Mini-batch CPU-to-GPU streaming in `trainer.py` trained `20`-epoch multimodal models (`148k` sequences) in `~7.5 s` (`full_concat_gru` / AMP `fp16`), `~136–173 s` (`full_gated_gru`), `~239–308 s` (`full_transformer_{gru,cnnlstm}`), and `~518–643 s` (`full_transformer_ssm` sequential recurrence), and `608k`-row `all_11_scenarios_sensor` models in `253–487 s`.

---

## J. Remaining Issues, Unsupported Assumptions & Honest Limitations

1. **`0.1 s` Horizon Unsupported on Real Data:** Excluded from real-data training/evaluation because `8` of `11` timestamped blockage scenarios have median sampling intervals `0.111–0.200 s > 0.1 s`, yielding `0` positive `y_0.1` samples in `s20` and `s21`.
2. **`scenario16` Missing Timestamps & Corrupt Frames:** Contains no CSV timestamp column (only `seq_index`), so it is audited (`9,827` rows, `150` sequences, `2` corrupt `.jpg` files, `6` `NaN` power rows) but excluded from time-based horizon labels `y_0.5 / y_1 / y_2`.
3. **Absent Camera Homography & LiDAR Extrinsics:** Raw DeepSense6G archives do not include ground-plane homography matrices (`H`) or camera-to-LiDAR calibration (`K_camera`, `T_lidar_camera`), so geometry projection notebooks (`05`, `06`) remain explicitly gated (`None`) rather than fabricated.
4. **Radar & 3D LiDAR Disjoint from Blockage Labels:** Explicit blockage archives only carry RGB, 60 GHz power, GPS, and 2D polar LiDAR (no Radar IQ, no 3D `.ply`). `RadarEncoder` and `LiDARPointEncoder` were validated on real `scenario32` `.npy`/`.ply` data without synthesizing fake blockage labels.
5. **Noisy Cross-Scenario Generalization on `s21` Without Vision (`all_11_scenarios_sensor`):** Scenario `21` lacks 2D LiDAR; when `all11_sensor_*` was evaluated on `s21`, unseen-scenario `AP @ 1.0 s` dropped to `~0.168` (`AUC ~0.59`), showing that 2D LiDAR drives the high non-vision score on `s24`/`s27`.
6. **Runtime Warnings Observed & Documented:**
   - `legacy_gru_y1` (re-run on `checkpoints/real_data/`): logged `Could not restore latest checkpoint (RNG state must be a torch.ByteTensor); starting fresh.` before training cleanly to `0.6731` PR-AUC / `0.8717` ROC-AUC on held-out test windows.
   - `legacy_gru_y1/metrics.json` saved a top-level `{ "y_1": ... }` schema (matching `models/training.py` callers), producing `NaN` columns on row 28 of `master_metrics.csv` when aggregated by notebook `10_final_results.ipynb` alongside flat/horizon JSONs.

---

## K. Synthetic vs. Real-Data Scientific & Engineering Conclusions

1. **RF Power Alone Cannot Predict Abrupt Real Blockages Far Ahead:** In synthetic knife-edge diffraction scenes, gradual fading before outage gave power-only models strong early warning; on real DeepSense6G recordings, received mmWave power remains high until just before physical occlusion (`power_gru` achieves `0.0457` AP on `multimodal_6_scenarios`, `0.1709` on `all_11_scenarios_sensor`), and heuristic `power_drop_rule` suffers `335` late detections out of `517` events.
2. **Pre-Occlusion Sensing (RGB Vision & 2D LiDAR) Enables True Proactive Handoff:** Real GPU YOLOv8n + optical flow + DeepSORT tracking provides `0.69–0.75` PR-AUC (`0.86–0.94` ROC-AUC) across completely unseen recording days/locations (`s21`, `s24`), cutting simulated outage duration by **`75%–80.4%`** with zero late triggers (`0/517`) at `2.3–4.3 FA/min`.
3. **Causal Episode Splitting Matters:** Real DeepSense6G CSVs pack disconnected recordings (gaps `> 100 s`) inside a single `seq_index=1`; splitting episodes cleanly on `dt > 2.0 s` is essential to prevent corrupted temporal windows and label lookahead leakage.

---

## L. Verification & Reproduction Instructions

### 1. Automated Test Suite Verification
Ran after all code and pipeline edits (`.\.venv\Scripts\python.exe -m pytest -q`):
- **Result:** **`68 passed, 5 warnings in 66.68s`** (covers existing synthetic/unit tests plus real-data extraction, episode splitting, `.npy->.mat` repair, `GatedFusion` CUDA fp16 AMP stability, and real `scenario21` pipeline integration in [test_real_data_pipeline.py](../tests/test_real_data_pipeline.py)).

### 2. Reproducing the Full Real-Data Pipeline (Windows PowerShell)
```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Validate & index all real blockage scenarios (reads extracted + streaming ZIPs)
python scripts\validate_and_index_real_data.py

# 3. Extract GPU YOLOv8n + optical flow + DeepSORT features (per scenario)
python scripts\extract_real_vision_features.py --scenarios 16 17 20 21 24 25 28

# 4. Validate real 3D LiDAR (.ply) & 4-antenna Radar (.npy) on scenario32
python scripts\validate_real_radar_lidar.py

# 5. Build leakage-free feature splits & export notebook CSV
python scripts\build_real_datasets.py
python scripts\export_notebook_real_csv.py

# 6. Run full GPU multi-horizon benchmark, ablations, handoff simulation & plots
python scripts\run_real_benchmark.py --bundles multimodal_6_scenarios all_11_scenarios_sensor --epochs 20 --batch-size 256 --seeds 0 1 2

# 7. Run verification suite
python -m pytest -q
```
