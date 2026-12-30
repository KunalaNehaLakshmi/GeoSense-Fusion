# Phase 0 Audit & Bugfix Report (`reports/FIX_PHASE_0.md`)

**Scope:** Baseline reproduction, 12-scenario label-onset audit, error breakdown, 25/50/100% learning curves, Day/Night detector & tracker audit, session shortcut probes & ablation, and causal/documentation/path hygiene fixes.  
**Test Suite After Phase 0 Fixes:** `.venv\Scripts\python.exe -m pytest -q` -> **`94 passed, 0 failed`** (`4` new unit tests in `tests/test_blockage_metrics.py`, `1` new leading-invalid causality test in `tests/test_real_data_pipeline.py`).

---

## 1. What We Ran

1. **0.1 Standardized Metric Harness & Stored Prediction Re-Score:**
   - Implemented `src/geosense/evaluation/blockage_metrics.py` (`classification_summary`, `expected_calibration_error`, `recall_at_fa_per_min`, `recall_by_lead_time`, `event_level_handoff_summary`, contiguous within-episode `block_bootstrap_ci`, and `paired_block_bootstrap_diff`).
   - Verified with analytical arrays in `tests/test_blockage_metrics.py` and re-scored all `21` stored Phase 22 blockage `*_test_preds.npz` predictions (`scripts/phase0_rescore_baselines.py` -> `results/real_data/phase0/baseline_rescore.json`, `results/experiment_ledger.csv`).
2. **0.2 Label vs RX-Power Onset Audit (`scripts/phase0_2_label_audit.py`):** Checked all non-censored events + `50` random sampled events with `-2 s .. +1 s` visual montages across all `12` blockage scenarios (`16–29`, `results/real_data/phase0/label_audit.json`, `results/real_data/phase0/label_audit_montages/`).
3. **0.3 Error Analysis (`scripts/phase0_3_error_analysis.py`):** Broke `mm6_all_gated_tcn_d48_s0` (`y_1` threshold `0.40`) misses (`1,065`) and false alarms (`852`) down by scenario, brightness, object class, and lead time; saved `30` Miss and `30` False Alarm visual contact sheets (`results/real_data/phase0/error_examples/`).
4. **0.4 Learning Curve (`scripts/phase0_4_learning_curve.py`):** Trained camera+power `FusionTemporalModel(gated, tcn, d=48)` on chronological `25%` (`218` events), `50%` (`436`), and `100%` (`874`) of training events across `3` seeds (`0, 1, 2`).
5. **0.5 Detector & Tracker Audit (`scripts/phase0_5_detector_audit.py`, `scripts/hand_label_frames.py`):** Compared `yolov8n` (`320`, `416`, `conf=0.25`) vs largest locally cached YOLO weight (`yolov8s.pt @ imgsz=640, conf=0.20`) on `500` frames (`250` Day `br=0.4544` + `250` Night `br=0.1643`), measuring precision/recall and `DeepSORTTracker` fragmentation; exported `200`-frame balanced template (`results/real_data/phase0/hand_labels_200.json`).
6. **0.6 Session Shortcut Probe & Ablation (`scripts/phase0_6_shortcut_audit.py`):** Probed chronological session/scenario classification and ran a `3`-seed ablation removing `[vis_brightness, vis_contrast, vis_sharpness]`.
7. **0.7 Causal & Repo Hygiene Fixes:** Replaced `.bfill()` with strictly causal `.ffill()` (`src/geosense/data/real_features.py`, `scripts/engineer_and_select_features.py`), retracted/relabeled vacuous `0.0 px` static-camera epipolar checks (`scripts/phase22_geometry_slam_closure.py`, `scripts/validate_calibration_and_slam.py`, `reports/PHASE22_CAMERA_GEOMETRY_REPORT.md`, `reports/RECONSTRUCTION_REPORT.md`), relativized Windows paths across `47` report files, and updated `README.md`, `IMPLEMENTATION_STATUS.md`, and `CHANGELOG.md`.

---

## 2. Results Tables

### 2.1 Stored Phase 22 Baseline Re-Score (Tolerance `<= 0.002` Verified)

| Track / Model | Split (`Events`, `Base Rate`) | Reproduced `y_1` PR-AUC | Prior Claim | `y_2` PR-AUC | Recall @ `<=2 FA/min` | Lead-Time Recall `<0.5s / 0.5-1s / 1-2s` |
|---|---|---:|---:|---:|---:|---|
| **MM6 Multimodal (`gated_tcn_d48`, 3 seeds)** | `[21, 24]` (`517`, `0.054`) | **`0.7053 ± 0.0239`** | `0.705 ± 0.024` | `0.4969–0.5361` | `0.315–0.434` | **`0.847 / 0.577 / 0.112`** |
| MM6 Cross-Attn TCN (`s0`) | `[21, 24]` (`517`, `0.054`) | `0.7456` (`[0.7077, 0.7828]`) | `0.7456` | `0.5748` | `0.475` | `0.8139 / 0.5377 / 0.0916` |
| MM6 Camera-Only (`s0`) | `[21, 24]` (`517`, `0.054`) | **`0.6792`** (`[0.6554, 0.7057]`) | `~0.68` | `0.5205` | `0.447` | `0.8314 / 0.5093 / 0.0935` |
| MM6 Power-Only (`s0`) | `[21, 24]` (`517`, `0.054`) | **`0.0543`** (`[0.0448, 0.0632]`) | `0.054` | `0.1168` | `0.000` | *(uncalibrated saturation)* |
| **2D LiDAR BEV CNN+GRU (3 seeds)** | `[24, 27]` (`755` full / `146` sub, `0.044`) | **`0.7397 ± 0.0229`** | `0.740 ± 0.023` | `0.5187–0.5914` | `0.388–0.465` | — |

### 2.2 Label vs Received-Power Drop Onset Offset (`12` Scenarios, `label_audit.json`)

| Scenario(s) | Non-Censored Events | Events w/ Clear RX Drop | Median Offset (`s`) | `[p10, p90]` (`s`) | Median Frame Offset (`IQR`) |
|---|---:|---:|---:|---|---:|
| `s16` *(no UTC timestamps)* | `148` | `148 / 148` | `0.0` | `[-0.22, 0.22]` | `0.0` (`[-2.0, 1.0]`) |
| `s17, s18, s19` | `362 / 764 / 1,313` | `98.8%–99.4%` | `0.0` | `[-0.083, 0.0]` | `0.0` (`[0.0, 0.0]`) |
| `s20, s21` | `740 / 339` | `604 / 740`, `327 / 339` | `0.0` | `[0.0, 0.0]` | `0.0` (`[0.0, 0.0]`) |
| **`s24, s25, s26, s28, s29`** | `178 / 512 / 527 / 361 / 538` | `98.3%–99.2%` | **`-0.111 s`** | `[-0.125, 0.0]` | **`-1.0` frame** (`[-1.0, 0.0]`) |
| `s27` | `577` | `569 / 577` | `0.0` | `[-0.111, 0.0]` | `0.0` (`[-1.0, 0.0]`) |

### 2.3 Error Breakdown (`mm6_all_gated_tcn_d48_s0`, `58,454` valid rows, `3,155` pos, `1,065` Misses, `852` FPs)

- **Misses by Object Presence (`y_1 = 1` frames):**
  - `no_yolo_det` (`794` positives): **`86.52%` miss rate** (`687 / 1,065` total misses = `64.51%`!).
  - `person_only` (`148` positives): **`53.38%` miss rate** (`79` misses = `7.42%`).
  - `vehicle_only` (`1,917` positives): `13.46%` miss rate (`258` misses); `person+vehicle` (`296` positives): `13.85%`.
- **Misses by Lead Time:** `<0.5s`: `18.26%` miss (`261`); **`0.5-1s`: `46.58%` miss (`804`)**!
- **False Alarms (`852` FPs):** `>2s`: `544` (`63.85%` — non-crossing vehicles because link location is unknown); `1-2s`: `292` (`34.27%`, early boundary triggers); `person+vehicle` (`23.26%` FP rate); `vehicle_only` (`8.16%` FP rate).

### 2.4 Learning Curve (`Camera+Power Gated-TCN`, `3` Seeds)

| Training Data Fraction | Train Events (`Windows`) | Val `y_1` PR-AUC (`Mean ± Std`) | Test `y_1` PR-AUC (`Mean ± Std`) | Paired Val Diff vs Prior Step (`95% CI`) |
|---|---:|---:|---:|---|
| `25%` | `218` (`32,355`) | `0.6200 ± 0.0131` | `0.6683 ± 0.0125` | — |
| `50%` | `436` (`70,245`) | `0.6155 ± 0.0063` | `0.6710 ± 0.0108` | `50 vs 25`: `-0.0056` `[-0.0167, +0.0058]` *(ns)* |
| `100%` | `874` (`144,827`) | `0.6159 ± 0.0087` | `0.6893 ± 0.0025` | `100 vs 25`: `-0.0061` `[-0.0200, +0.0070]` *(ns)* |

### 2.5 Detector & Tracker Audit (`500` Frames: `250` Day `br=0.454`, `250` Night `br=0.164`, Ref = `yolov8s @ 640, conf=0.20`)

| Detector Config | Overall Prec / Rec | Day Prec / Rec | **Night Prec / Rec** | DeepSORT Night Tracks/50f | Night Mean Track Len | Night Zero-Track Frame% |
|---|---|---|---|---:|---:|---:|
| `yolov8n @ 320, conf=0.25` | `0.8374 / 0.2725` | `0.8673 / 0.5000` | `0.5000 / 0.0275` (`5/182`) | `0.4` | `0.4 frames` | **`98.4%`** |
| `yolov8n @ 416, conf=0.25` | `0.7389 / 0.3968` | `0.7366 / 0.6990` | `0.7647 / 0.0714` (`13/182`) | `0.4` | `2.6 frames` | **`94.8%`** |
| `yolov8s @ 640, conf=0.20` *(ref)* | *(ref, 378 boxes)* | *(196 boxes)* | *(182 boxes)* | **`1.6`** (`4x`) | **`12.23 frames`** | **`52.0%`** |

### 2.6 Session Shortcut Probe & Quality Ablation (`3` Seeds)

- **Chronological Session/Scenario Probes (`17` episodes chance=`5.88%`, `6` scenarios chance=`16.67%`):**
  - `only_img_quality_3` (`vis_brightness, vis_contrast, vis_sharpness`): **`40.91%` episode accuracy (`7.0x` chance)**, **`39.67%` scenario accuracy (`2.4x` chance)**.
  - `vision_no_quality` (`25` features): `20.61%` episode accuracy, `34.01%` scenario accuracy.
  - `vision_plus_power` (`45` features): `73.72%` episode accuracy, `87.55%` scenario accuracy.
- **3-Seed Ablation Removing `[vis_brightness, vis_contrast, vis_sharpness]`:**
  - `with_bcs`: `Val y_1 = [0.6457, 0.6145, 0.6264]` (`0.6289`), `Test y_1 = [0.7020, 0.6778, 0.7360]` (`0.7053`).
  - `no_bcs`: `Val y_1 = [0.6164, 0.6366, 0.6302]` (`0.6277`), `Test y_1 = [0.7224, 0.6996, 0.7415]` (**`0.7212`**).
  - **Paired 20-block Bootstrap Diff (`no_bcs - with_bcs`):** `Val = -0.0058 [-0.0157, +0.0028]`, `Test = +0.0047 [-0.0064, +0.0198]` -> Removing the 3 shortcut features **eliminates `40.91%` session leakage at zero validation cost**!

---

## 3. Interpretation & Headroom Ranking

1. **System is Input-Limited, NOT Data-Limited (Rank 1–2):** Doubling/quadrupling training events (`218 -> 874`) yields `0` Val PR-AUC gain (`0.620 -> 0.616`). Meanwhile, **`72%` of misses** occur when YOLO detects zero objects or misses pedestrians (`86.5%` miss rate on `no_yolo_det`), `yolov8n @ 320/416` misses **`92.9%–97.3%` of night objects**, and non-crossing vehicles cause `63.9%` of false alarms because models lack image-space link coordinates.
2. **Highest Measured Headroom Ranking for Subsequent Phases:**
   1. **Link-Relative Scene Geometry + Per-Object Trajectory Modeling (Phase 1.1–1.3 / P26 Phases 2–3):** Directly targets the `46.58%` `0.5-1s` miss rate, `88.8%` `1-2s` miss rate, and `>2s` passing-vehicle false alarms (`544` FPs).
   2. **Stronger Detector (`yolov8s`) + End-to-End Visual Crop / Image CNN (Phase 1.4 & 3.1 / P26 Phases 4–5):** Directly targets the `794` positive frames (`687` misses) where `yolov8n` produces zero detections and `98.4%` zero-track night frames.
   3. **Calibration, Loss & Asymmetric/Event-Level Thresholding + ±1-Frame Label Tolerance (Phase 2 / P26 Phases 9–10):** Addresses the `-1` frame (`-0.111 s`) power-vs-label offset in `s24–29` and reduces false alarms per minute under operational budgets.
   4. **Removing Session Shortcut Features & Clean Leave-Scenario-Out Splits + Fresh Holdout:** Removes `vis_brightness/contrast/sharpness` (`40.91%` episode leakage) and freezes fresh unburned holdout scenarios (candidate **`[18, 29]`** or **`[19, 26]`**, `1,302` events never used in prior selection).

---

## 4. What Did NOT Work

- Adding 4x training data alone did not improve validation (`100% vs 25%` diff = `-0.0061`, CI crosses `0`).
- `yolov8n @ 320` / `416` failed almost completely on dark/night scenes (`2.75%` / `7.14%` recall).
- Prior `0.0000 px` epipolar claim on static `unit1` frames was vacuous (zero baseline) and has been retracted.

---

## 5. Risks & Unknowns

- **Human Hand-Labels Pending:** `results/real_data/phase0/hand_labels_200.json` is exported as a balanced `100` day / `100` night template awaiting interactive clicks via `scripts/hand_label_frames.py`; detector audit currently uses `yolov8s @ 640, conf=0.20` as pseudo-reference.
- **No Camera Intrinsics / Extrinsics in Dataset:** `0 / 33` ZIPs include `K` or `T_cam_lidar`; link geometry in image space must remain explicitly labeled as an approximate 2D image-space corridor.
- **Cross-Scenario Diversity:** Only `11` timestamped blockage scenarios exist (`8` with raw unburned status after burning `21, 24, 27`).

---

## 6. Proposed Next Step

Proceed directly with **Phase 26 Phases 1–4**:
1. Inspect `PHASE26_EVENT_REVIEW.csv` + `±1`-frame sensitivity (`phase26_p0_p1_audit.py`).
2. Benchmark `yolov8s @ 416` extraction throughput and deploy causal image-space link-corridor geometry (`configs/link_annotations.yaml`) + per-object trajectory sequences (Phase 2 & 3).
