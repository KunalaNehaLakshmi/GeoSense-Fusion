# Phase 1: Complete Project Audit (`GeoSense-Fusion` v0.4.1)

**Workspace:** `.`  
**Audit Date:** 2026-11-27  
**Python Environment:** `.venv` (Python 3.11.9, PyTorch `2.11.0+cu128` on NVIDIA GeForce RTX 4050 Laptop GPU 6.0 GB, scikit-learn `1.9.1`, pandas `3.1.1`, numpy `2.4.6`, OpenCV `5.1.0`)

---

## 1. Existing Project Architecture

`GeoSense-Fusion` is structured as a `src/`-layout Python package (`pyproject.toml`, `version = "0.4.1"`) for geometry-grounded, missing-modality-aware mmWave blockage prediction and proactive handoff simulation:

```text
data/raw (ZIP archives)
  -> data/audit.py / data/deepsense.py / data/scenario_adapter.py
  -> perception (MOGDetector / YOLODetector, Farneback optical flow, DeepSORTTracker)
  -> geometry (CameraModel, LOSLink, WorldTracker EKF, MRF tools, VisualOdometry, ORBSLAM3Adapter)
  -> sensors (lidar.py, radar.py)
  -> processing/sequence.py (synthetic causal pass) & processing/calibration.py
  -> models (ConcatFusion / GatedFusion / MaskedTransformerFusion + GRU / CNNLSTM / SSM)
  -> models/trainer.py (windowing, masked BCE, Platt calibration, TorchScript export)
  -> decision/handoff.py (threshold/cooldown trigger + event-level outage simulator)
  -> experiments/benchmark.py & pipeline_stages.py
```

---

## 2. Existing Implemented Modules (`src/geosense/`)

| Subpackage / Module | Purpose |
|---|---|
| `src/geosense/checkpointing.py` | Atomic JSON/bytes writes, SHA-256 `fingerprint`, `RunLedger`, `resumable_map`. |
| `src/geosense/pipeline.py` | 23-stage dependency graph `GeoSensePipeline` (requires explicit stage runner bindings). |
| `src/geosense/pipeline_stages.py` | 5-stage `SyntheticPipeline` (`calibrate_measurements` -> `simulate_and_process` -> `label_audit` -> `benchmark` -> `final_report`). |
| `src/geosense/utils.py` | `set_seed`, `environment_report`, `save_json`. |
| `src/geosense/data/audit.py` | `inventory(root)` and `inspect_csv(path)` for file/CSV discovery. |
| `src/geosense/data/deepsense.py` | `DeepSenseScenario` conservative file inventory, CSV loader, glob finder. |
| `src/geosense/data/schema.py` | `ScenarioSchema` dataclass validating required column presence. |
| `src/geosense/data/labels.py` | Timestamp-aware `future_event_labels`, `grouped_future_event_labels`, `validate_binary_labels` (truncated unknown future windows -> `NaN`). |
| `src/geosense/data/splits.py` | `chronological_split` and `group_split`. |
| `src/geosense/data/synchronization.py` | Causal `nearest_timestamp_join` (`pd.merge_asof(..., direction='backward')`). |
| `src/geosense/data/scenario_adapter.py` | `ScenarioConfig`, `latlon_to_local`, `blockage_from_power`, `process_scenario` (maps a single camera+power+GPS CSV folder into the 72-column feature table). |
| `src/geosense/perception/detector.py` | `Detection` dataclass and `YOLODetector` (Ultralytics wrapper). |
| `src/geosense/perception/classical_detector.py` | `MOGDetector` (MOG2 background subtraction + morphology + connected components + HSV/BGR histogram embedding). |
| `src/geosense/perception/optical_flow.py` | Farneback dense optical flow and per-box flow summary. |
| `src/geosense/perception/tracking.py` | `DeepSORTTracker` (8-state Kalman box filter, Mahalanobis gating, age cascade, appearance cosine gallery, JSON state serialization). |
| `src/geosense/perception/sequence.py` | `ResumableTrackingSequence` frame-by-frame tracker state persistence. |
| `src/geosense/perception/augment.py` | Weather augmentation (fog/rain/brightness/noise) for synthetic camera frames. |
| `src/geosense/geometry/camera_model.py` | `CameraModel` (lookat, `project`, `pixel_to_ray`, `backproject_to_plane`, numerical Jacobian `ground_point_covariance`, `estimate_pose_from_points` via `cv2.solvePnPRansac`). |
| `src/geosense/geometry/calibration.py` | `calibrate_camera`, `estimate_homography`, `stereo_rectify`. |
| `src/geosense/geometry/primitives.py` | `point_to_segment_distance`, `transform_points_homography`, `project_lidar_to_camera`. |
| `src/geosense/geometry/frames.py` | `FrameGraph` rigid 4x4 homogeneous transform resolver. |
| `src/geosense/geometry/los.py` | `LOSLink`, `fresnel_radius`, `point_in_cone`, `first_crossing_time`, Monte-Carlo `blockage_probability`. |
| `src/geosense/geometry/world_tracker.py` | `WorldTracker` multi-sensor EKF (`camera`, `radar` XY+Doppler, `lidar`) with Huber-style robust update and `GATE_FLOOR = 0.8` m. |
| `src/geosense/geometry/uncertainty.py` | `propagate_linear`, `constant_velocity_model`, `monte_carlo_corridor_probability`. |
| `src/geosense/geometry/mrf.py` | `mean_field_binary_mrf`, `causal_mean_field`, `chain_potts_map`, `gaussian_chain_smooth`. |
| `src/geosense/geometry/reconstruction.py` | SIFT/ORB feature matching, RANSAC fundamental matrix, DLT triangulation. |
| `src/geosense/geometry/visual_odometry.py` | `relative_pose_from_matches`, `VisualOdometry` (ORB + Essential matrix). |
| `src/geosense/geometry/slam.py` | `ORBSLAM3Adapter` subprocess wrapper (requires external ORB-SLAM3 binary/vocab). |
| `src/geosense/sensors/radar.py` | `range_doppler_map` (2D FFT on complex IQ), `remove_static_clutter`. |
| `src/geosense/sensors/lidar.py` | `load_xyz` (binary float32 XYZ/XYZI), `filter_points`, `cluster_points` (cKDTree connected components). |
| `src/geosense/features/store.py` | `FeatureStore` fingerprint-keyed pickle cache. |
| `src/geosense/features/windows.py` | `make_windows` (`N x T x F` sliding window builder). |
| `src/geosense/processing/calibration.py` | `ClassVoter`, `MeasurementCalibration`, `fit_class_model`, `fit_calibration`, `nees_report`, `ensure_calibration`. |
| `src/geosense/processing/sequence.py` | `process_sequence` (synthetic scene causal feature generator). |
| `src/geosense/models/baselines.py` | `logistic_baseline`, `histogram_gradient_boosting` (scikit-learn pipelines). |
| `src/geosense/models/gru.py` | `GRUBlockageClassifier` (single-horizon PyTorch GRU). |
| `src/geosense/models/training.py` | `train_gru_classifier`, `predict_probabilities` (PyTorch DataLoader + AMP + `.latest.pt` resume). |
| `src/geosense/models/fusion.py` | `ConcatFusion`, `GatedFusion`, `MaskedTransformerFusion` (`(B, M, d)` + availability mask `(B, M)`). |
| `src/geosense/models/temporal.py` | `GRUHead`, `CNNLSTMHead`, `SSMHead` (`SelectiveSSMBlock` pure-PyTorch S6 recurrence). |
| `src/geosense/models/fusion_model.py` | `FusionTemporalModel` (`proj -> fusion -> temporal head -> (B, n_horizons)`). |
| `src/geosense/models/trainer.py` | `build_arrays`, `drop_modalities`, `fit` (masked pos-weighted BCE, modality dropout, early stopping, Platt calibration), `predict_proba`, `horizon_metrics`, `export_model`. |
| `src/geosense/models/sensor_encoders.py` | `LiDARPointEncoder` (PointNet-style MLP + masked max-pool) and `RadarEncoder` (MLP). |
| `src/geosense/decision/handoff.py` | `HandoffConfig`, `HandoffDecisionLayer`, `blockage_events`, `simulate_handoff`, `oracle_risk`. |
| `src/geosense/evaluation/metrics.py` | `binary_metrics` (accuracy, precision, recall, F1, confusion matrix, Brier, PR-AUC, ROC-AUC). |
| `src/geosense/evaluation/calibration.py` | `calibration_summary` (ECE), `fit_isotonic`. |
| `src/geosense/evaluation/profiling.py` | `profile_call` (wall latency + `tracemalloc`). |
| `src/geosense/evaluation/report.py` | `write_evaluation_report`. |
| `src/geosense/experiments/dataset.py` | Synthetic benchmark split specs (`SPECS`), `ensure_sequence`, `build_all`. |
| `src/geosense/experiments/benchmark.py` | Synthetic benchmark runner (`CONFIGS`, `tune_threshold`, `tune_threshold_budget`, `evaluate_handoff`, `run`). |
| `src/geosense/experiments/ablation.py` | `ablation_configs` generator. |
| `src/geosense/experiments/tracking.py` | `ExperimentTracker` JSONL logger. |
| `src/geosense/sim/scene.py` | Synthetic 3D scene generator, OpenCV renderer, knife-edge power model, radar/LiDAR/GPS simulators. |

---

## 3. Existing Model Architectures

1. **Classical Baselines (`models/baselines.py`):**
   - `logistic_baseline`: `SimpleImputer(median, add_indicator=True) -> StandardScaler -> LogisticRegression(class_weight="balanced")`.
   - `histogram_gradient_boosting`: `SimpleImputer(median) -> HistGradientBoostingClassifier`.
2. **Single-Horizon Sequence Classifier (`models/gru.py`):**
   - `GRUBlockageClassifier`: `nn.GRU -> LayerNorm -> Dropout -> Linear(hidden, 1)`.
3. **Multimodal Temporal Architecture (`models/fusion_model.py`):**
   - Per-modality linear projector (`Linear -> GELU -> LayerNorm` to `d=48`), zeroing unavailable modalities (`x[n] * avail[..., i:i+1]`).
   - Fusion layer (`FUSIONS`): `ConcatFusion`, `GatedFusion` (masked softmax attention), `MaskedTransformerFusion` (CLS token + learnable modality embeddings + `TransformerEncoder` with `src_key_padding_mask`).
   - Temporal head (`HEADS`): `GRUHead`, `CNNLSTMHead` (`Conv1d -> GELU -> LSTM`), `SSMHead` (`SelectiveSSMBlock` pure-PyTorch S6 recurrence).
   - Output: `(B, n_horizons)` logits, calibrated post-hoc per horizon via Platt scaling (`fit_platt`).
4. **Raw Sensor Encoders (`models/sensor_encoders.py`):**
   - `LiDARPointEncoder` (`BxNxC` -> `Bx128` via MLP + masked max-pool) and `RadarEncoder` (`BxTxF` -> `Bx128` via temporal mean + MLP). Currently **unused** by `trainer.py`, `benchmark.py`, and `scenario_adapter.py`.

---

## 4. Existing Data-Loading, Training, and Evaluation Workflows

* **Synthetic workflow (`scripts/run_end_to_end.py` -> `SyntheticPipeline` -> `experiments/benchmark.py`):**
  Generates 60 synthetic sequences (`v4.1.0`) cached as `(df, diag)` pickles under `data/processed/synthetic/v4.1.0/`, trains 10 model configurations in `artifacts/models/`, runs validation-tuned handoff simulations, and writes `results/synthetic_benchmark.json` and `results/SYNTHETIC_BENCHMARK.md`.
* **Real-data workflow (scaffolded only):**
  - `scripts/download_data.py`: HTTP downloader + `safe_extract` (uses `zf.testzip()` and path-traversal check).
  - `scripts/audit_scenario.py`: wraps `DeepSenseScenario.inventory()`.
  - `data/scenario_adapter.py`: `process_scenario(ScenarioConfig, detector)` reads a single CSV (`image_col`, `power_col`, `gps_cols`/`latlon_cols`, optional `blockage_col`), runs detector + DeepSORT + `CameraModel` + `WorldTracker`, emits 72-column DataFrame with `rad_*` and `lid_*` zeroed (`rad_ok=0.0`, `lid_ok=0.0`).
  - `notebooks/01`–`10`: parameterized exploratory/training templates with `CSV_PATH = None`, `IMAGE_DIR = None`, etc.

---

## 5. Existing Notebooks & Dependency Order

| Notebook | Purpose | Current State |
|---|---|---|
| `00_environment.ipynb` | Verify Python, Torch, CUDA, OpenCV, pandas, write `results/environment_report.json` | Runnable |
| `01_dataset_audit.ipynb` | Inventory `data/raw` and sample CSVs | Runnable (only scans unzipped CSVs currently) |
| `02_eda_labels.ipynb` | Label balance & timestamp cadence inspection | Gated (`CSV_PATH = None`) |
| `03_baselines.ipynb` | Chronological split + `logistic_baseline` | Gated (`CSV_PATH = None`) |
| `04_detection_tracking.ipynb` | Ultralytics YOLO detection cache (`resumable_map`) | Gated (`IMAGE_DIR = None`) |
| `05_camera_geometry.ipynb` | Homography & `point_to_segment_distance` sanity check | Gated (`H = None`) |
| `06_3d_reconstruction.ipynb` | LiDAR-to-camera projection check | Gated (`T_lidar_camera = None`) |
| `07_los_risk_features.ipynb` | LOS segment distance unit example | Toy example only |
| `08_temporal_fusion.ipynb` | Grouped/chronological windowing + `train_gru_classifier` | Gated (`CSV_PATH = None`) |
| `09_evaluation_handoff.ipynb` | `binary_metrics` smoke test | Toy arrays only |
| `10_final_results.ipynb` | Aggregates `results/*metrics*.json` into `master_metrics.csv` | Runnable |
| `11_end_to_end_synthetic.ipynb` | Runs `process_sequence` + displays synthetic benchmark | Synthetic only |

---

## 6. Existing Dependencies

* Core (`requirements.txt`): `numpy>=1.26,<3`, `pandas>=2.2`, `scipy>=1.12`, `scikit-learn>=1.4`, `matplotlib>=3.8`, `seaborn>=0.13`, `tqdm>=4.66`, `PyYAML>=6.0`, `requests>=2.31`, `ipywidgets>=8.1`, `ipykernel>=6.29`, `jupyter>=1.0`, `opencv-python>=4.9`, `Pillow>=10.2`, `joblib>=1.3`, `pytest>=8.0`, `torch>=2.2`.
* Vision (`requirements-vision.txt`): `ultralytics>=8.3` (installed: `8.4.220`).
* Geometry (`requirements-geometry.txt`): `opencv-contrib-python>=4.9` (not installed to avoid conflicting with `opencv-python`).

---

## 7. Existing Bugs, Gaps, and Incomplete Implementations

1. **RAM-resident tensor loading in `models/trainer.py` (`_tensors` / `fit`):**
   `fit()` moves the **entire** `train` dict (`{modality: (N, T, D)}`) onto `device` (GPU/RAM) at once (`_tensors(train, device)`), and `predict_logits()` moves all evaluation tensors onto `device` before slicing batches. For large real datasets (tens/hundreds of thousands of windows) or image/point-cloud tensors, this will exhaust 6 GB GPU VRAM / 16 GB RAM.
2. **`models/trainer.py` has no `DataLoader`, mixed precision (`autocast`), or LR scheduler**, and hardcodes `HORIZON_COLS = ("y_0.1", "y_0.5", "y_1")` and `export_model` hardcodes `T = 10`. Also `float(loss)` on line 156 triggers a PyTorch UserWarning (`loss.detach()` missing).
3. **`data/scenario_adapter.py` limitations for real DeepSense6G:**
   - Assumes a single flat CSV with one `power_col` scalar (DeepSense6G scenarios frequently ship 64-beam mmWave power vectors saved in `.txt`/`.npy`/`.mat` or multi-beam columns, and multiple sequences/recordings per scenario or multiple scenarios).
   - Hardcodes `t = np.arange(n) / cfg.fps` instead of parsing real timestamps (`time_stamp` / `timestamp`) when present.
   - Always zeroes out `rad_*` and `lid_*` (`rad_ok = 0.0`, `lid_ok = 0.0`), and has no real-data radar/LiDAR parsing path.
   - Hardcodes `S.IMG_W` / `S.IMG_H` in `pixel_feature_vector(pix)` (`processing/sequence.py:66-68`) instead of `cfg.process_size`!
   - `MOGDetector` requires a static camera and stationary background; moving-vehicle scenarios or single-frame sequences will fail with MOG2 unless `YOLODetector` or visual appearance features are used.
   - Cannot fabricate metric 3D `CameraModel` poses (`camera_K`, `camera_pos`, `camera_yaw_pitch_deg`) unless real calibration exists or is documented in the scenario.
4. **`models/sensor_encoders.py` is disconnected:** `LiDARPointEncoder` and `RadarEncoder` have no dataset loader or training loop wired to `FusionTemporalModel`.
5. **Notebook `01_dataset_audit.ipynb`:** `inventory(RAW)` lists `.zip` files as rows, while `RAW.rglob("*.csv")` finds `0` CSVs before extraction.
6. **`configs/project.yaml`:** `dataset.scenario_id`, `gps_columns`, `receive_power_columns`, `radar_path`, `lidar_path` are all `null`/empty placeholders; `configs/calibration/` only contains `.gitkeep`.
7. **`scripts/pipeline_status.py`:** Does not add `src` to `sys.path` (works only because package is installed editable in `.venv`).

---

## 8. Synthetic-Only Components vs Reusable Components

* **Synthetic-only (keep isolated, never use in real-data training/evaluation):**
  `src/geosense/sim/scene.py`, `src/geosense/processing/sequence.py` (`process_sequence`), `src/geosense/processing/calibration.py` (`CAL_RUNS`, `ensure_calibration`), `src/geosense/perception/augment.py`, `src/geosense/experiments/dataset.py`, `src/geosense/experiments/benchmark.py`, `src/geosense/pipeline_stages.py` (`SyntheticPipeline`), `scripts/generate_synthetic_dataset.py`, `scripts/run_synthetic_demo.py`, `scripts/run_benchmark.py`, `scripts/run_end_to_end.py`, `scripts/diagnostics_ceiling.py`, `scripts/compare_versions.py`, `data/processed/synthetic/`, `artifacts/models/`.
* **Reusable unchanged (or with minimal/safe extensions):**
  - `checkpointing.py`, `utils.py`, `data/audit.py`, `data/deepsense.py`, `data/labels.py`, `data/splits.py`, `data/synchronization.py`, `data/schema.py`
  - `models/fusion.py`, `models/temporal.py`, `models/fusion_model.py`, `models/gru.py`, `models/baselines.py`, `models/sensor_encoders.py`
  - `evaluation/metrics.py`, `evaluation/calibration.py`, `evaluation/profiling.py`, `evaluation/report.py`
  - `decision/handoff.py`
  - `geometry/*` (only when real calibration / metric coordinates exist)
  - `perception/detector.py`, `perception/tracking.py`, `perception/optical_flow.py`
* **Need modification / real-data extension:**
  - `models/trainer.py` (chunked / CPU-backed batching to GPU, AMP, LR scheduler, gradient clipping, configurable `T` / `label_cols` / metrics logging).
  - `data/scenario_adapter.py` & new real-data parsing/preprocessing modules (adapted to actual ZIP structures discovered in Phase 2).
  - `scripts/download_data.py` (`safe_extract` does full `testzip()` upfront; safe per-scenario extraction into `data/extracted/`).
  - Notebooks `01`–`10` (parameterized to point to real extracted/processed datasets, splits, and `results/real_data/`).
