# Changelog

## Phase 26 — Geometry-Aware, Trajectory-Based Proactive mmWave Blockage Prediction (2026-12-02)
### Added
* **Causal Image-Space LOS & Per-Object Trajectory Pipeline:** `configs/link_annotations.yaml` (Train/Val delta-derived 2D corridor priors + ORB stability audits), `src/geosense/data/los_geometry.py` (`27` per-object `OBJ_FEAT_COLS` + `20` `LOS_FRAME_COLS`), and `src/geosense/models/trajectory_models.py` (7 architectures including `GeomAwareTrajectoryTCN` & `GeomAwareMultiObjectFusion` with masked `Noisy-OR` head).
* **Full `yolov8s @ 416` Cache & Tracker Benchmark (`scripts/phase26_extract_detections.py`, `scripts/phase26_phase2_3_4_experiments.py`):** `556,627` frames extracted (`s17, s20, s21, s24, s25, s28` + post-freeze locked `[18, 29]`); `ds20 / ds25 / bt20` comparison + `T=10/27/45` history sweep (`3` seeds).
* **Unburned Locked Holdout `[18, 29]` Evaluation & Ensembles (`scripts/phase26_eval_p4_winner_and_holdout.py`, `scripts/phase26_phase9_to_12_suite.py`):**
  * `p26_geom_fusion_p4_ens3` (`T=27, wbce`): Val `y_1 = 0.6640`, Test `y_1 = 0.7381` (`+0.0361 [+0.0163, +0.0660]` vs Phase 22 `s0`), Locked `[18, 29]` `y_1 = 0.7174 [0.7045, 0.7312]` (`y_2 = 0.5603`, `1–2 s` recall `28.68%`).
  * `p11_2_cam_traj_only_ens3` (`T=27, focal_g1.5`): Val `y_1 = 0.6417`, Test `y_1 = 0.7194`, Locked `[18, 29]` `y_1 = 0.7223 [0.7074, 0.7373]`, simulated outage reduction `85.21%` @ `4.80 FA/min`.
* **End-to-End Pixel CNN, Power-64 Noise, LiDAR & Cross-Scenario Suite (`scripts/phase26_phase5_end2end_cnn.py`, `src/geosense/data/phase26_power_lidar.py`, `scripts/phase26_phase6_7_8.py`):** Verified negative results for raw `EffNet-B0`/`ResNet-18` crop CNNs (`0.10–0.30`), `Power-64` causal denoising saturation (`0.3521`), and added `2D-LiDAR` scalar corridor overfitting (`0.4455`), plus `4`-fold Dev LOSO (`0.3203 ± 0.0704`) & `12`-scenario eligibility matrix.
* **Phase 26 Regression Tests & Deliverables:** Added `tests/test_los_geometry.py`, `tests/test_trajectory_models.py`, `tests/test_phase26_regressions.py` (`101` tests passing); compiled `reports/PHASE26_*.md/.csv`, `REPRODUCE.md`, and `.gitignore` checkpoint hygiene.

### Fixed
* **`ByteTracker.update()` tuple unpacking bug** in `src/geosense/data/los_geometry.py` (`res = tracker.update(dets); tracks = res[0] if isinstance(res, tuple) else res`).
* **Held-out Power-64 scaling leakage check:** Added zero-leakage `dev_no18_29_p26_hybrid_tcn_s0` checkpoint (`Val y_1 = 0.3337`).

---

## Phase 0 Fix & Audit Program (2026-11-30)
### Fixed
* **Non-causal `bfill()` in power feature cleaning removed** (`src/geosense/data/real_features.py`, `scripts/engineer_and_select_features.py`): replaced `.ffill().bfill().fillna(0.0)` with strictly causal `.ffill()` before rolling stats + `.fillna(0.0)` afterwards; added regression causality test with leading invalid frames in `tests/test_real_data_pipeline.py`.
* **Vacuous static-camera epipolar verification retracted/relabeled** (`scripts/phase22_geometry_slam_closure.py`, `scripts/validate_calibration_and_slam.py`, `reports/PHASE22_CAMERA_GEOMETRY_REPORT.md`, `reports/RECONSTRUCTION_REPORT.md`): clearly marked `0.0 px` Sampson errors on stationary cameras as vacuous displacement checks only.
* **Absolute Windows repo paths relativized** across `47` markdown reports under `reports/` (`scripts/phase0_7_relativize_report_paths.py`).
* **Repo status docs synchronized** (`README.md`, `IMPLEMENTATION_STATUS.md`, `CHANGELOG.md`) with verified real-data status, honest failures, and unverified items.

### Added
* `src/geosense/evaluation/blockage_metrics.py` + `tests/test_blockage_metrics.py`: standardized PR-AUC, ROC-AUC, FA/min-budget recall, lead-time bucket recall, ECE, handoff metrics, contiguous within-episode block bootstrap, and paired-difference bootstrap CIs.
* `src/geosense/experiments/ledger.py` + `results/experiment_ledger.csv`: append-only reproducible experiment tracking ledger.
* Phase 0 audit scripts & outputs (`results/real_data/phase0/`, `reports/FIX_PHASE_0.md`): baseline rescore (`phase0_rescore_baselines.py`), 12-scenario label-onset audit (`phase0_2_label_audit.py`), error breakdown (`phase0_3_error_analysis.py`), 25/50/100% learning curve (`phase0_4_learning_curve.py`), 500-frame Day/Night detector audit + interactive labeler (`phase0_5_detector_audit.py`, `scripts/hand_label_frames.py`), and session shortcut audit (`phase0_6_shortcut_audit.py`).

## 0.4.1
* Synthetic v0.4.1 release (see `results/RESULTS_SUMMARY.md` and prior history below).

## 0.4.0
* Audited synthetic v0.3 bugs: event-level handoff simulator rewrite, causal NaN tail labels, DeepSORT gallery state, continuous-time LOS crossing, knife-edge sim power fade, 51 unit tests.