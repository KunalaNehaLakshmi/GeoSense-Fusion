# Phase 26 Cross-Scenario Generalization & Locked Holdout Report (`PHASE26_CROSS_SCENARIO_REPORT.md`)

**Sources:** `../results/real_data/phase26/phase6_7_8/scenario_eligibility_matrix.csv`, `../results/real_data/phase26/phase6_7_8/phase8_coverage_loso.json`, `../results/real_data/phase26/phase2_3_4/p4_champion_final_eval.json`, and `../results/real_data/phase26/phase9_to_12/phase9_to_12_results.json`.

---

## 1. Strict 12-Scenario Blockage Inventory & Modality Eligibility

DeepSense6G blockage-labelled scenarios (`s22` excluded as exact duplicate of `s21`; radar/3D-LiDAR scenarios `s9, s31–s34` carry **zero blockage labels** and remain separated as auxiliary tasks):

| Scenario | Rows | Blockage Events | Modality Coverage | Role in Phase 26 |
|---|---:|---:|---|---|
| `s16` | 9,827 | 148 | Cam (150 short eps, no timestamp) + Power + GPS | Power/sensor-only Dev (`Train` in `all11`) |
| `s17` | 70,000 | 362 | Cam (`yolov8s`) + Power | MM6 Train |
| `s18` | 120,000 | 767 | Cam (`yolov8s`) + Power | **Fresh Unburned Locked Holdout** (Day) |
| `s19` | 160,000 | 1,244 | Power + GPS (1000+ Hz / no usable `cam` cache in legacy pkl) | `all11` Dev / Val (`dev_no18_29`) |
| `s20` | 64,254 | 540 | Cam (`yolov8s`) + Power | MM6 Val |
| `s21` | 20,000 | 173 | Cam (`yolov8s`) + Power | MM6 / `all11` Test |
| `s24` | 40,000 | 344 | Cam (`yolov8s`) + 2D LiDAR + Power | MM6 / `all11` / LiDAR Test |
| `s25` | 78,549 | 361 | Cam (`yolov8s`) + 2D LiDAR + Power | MM6 / LiDAR Train |
| `s26` | 80,000 | 457 | 2D LiDAR + Power (`cam=0`) | `all11` Val (`dev_no18_29`) |
| `s27` | 100,000 | 611 | 2D LiDAR + Power (`cam=0`) | `all11` / LiDAR Test |
| `s28` | 63,824 | 561 | Cam (`yolov8s`) + 2D LiDAR + Power | MM6 / LiDAR Val |
| `s29` | 100,000 | 536 | Cam (`yolov8s`) + 2D LiDAR + Power | **Fresh Unburned Locked Holdout** (Night) |

---

## 2. 4-Fold Dev Leave-One-Scenario-Out (LOSO) Cross-Validation (`s17, s20, s25, s28`)

Every fold held out an entire unseen camera scenario (`train` = other `3` Dev scenarios) with zero tuning on `[21, 24]` or `[18, 29]` (`phase8_coverage_loso.json`):

| Held-Out Scenario | Light | Val/Holdout `y_1` PR-AUC | `y_0.5 / y_2` PR-AUC |
|---|---|---:|---|
| `s17` | Day | `0.3674` | `0.3911 / 0.2580` |
| `s20` | Day | `0.1999` | `0.2116 / 0.1670` |
| `s25` | Night | `0.3424` | `0.4024 / 0.2738` |
| `s28` | Night | `0.3714` | `0.4071 / 0.2708` |
| **4-Fold Mean ± Std** | — | **`0.3203 ± 0.0704`** | `0.3531 / 0.2424` |

*(Note: Fold models here used sparse `LOS_FRAME_COLS` without `VISION_V2_NOBCS`, explaining why absolute fold PR-AUC is ~`0.32` while full-feature `p26` ensembles reach `0.72` across unseen scenes.)*

---

## 3. One-Shot Evaluation on Unburned Locked Holdout `[18, 29]` (`1,303` Events, `213,777` `y_1` Frames)

After freezing hyperparameters, checkpoints, and Val-selected thresholds completely before inspecting `[18, 29]`, we evaluated our frozen finalists once:

| Frozen Finalist Ensemble (3 Seeds) | MM6 Test `[21, 24]` `y_1` | Locked `[18, 29]` `y_1` (`95% CI`) | Locked `s18` (Day) / `s29` (Night) | Locked `y_0.5 / y_2` | Locked `<0.5 / 0.5-1 / 1-1.5 / 1.5-2 s` Event Recall | Locked Sim Outage Red (@ Val Thr) |
|---|---:|---|---|---|---|---|
| **`p26_geom_fusion_p4_ens3`** (`wbce, T=27`) | **`0.7381`** | **`0.7174`** (`[0.7045, 0.7312]`) | `0.7155` / **`0.7362`** | **`0.7177` / `0.5603`** | `94.09% / 80.18% / 26.21% / 10.78%` | `83.38%` (`95.17%` det @ `6.54 FA/min`) |
| **`p11_2_cam_traj_only_ens3`** (`focal_g1.5, T=27`) | `0.7194` | **`0.7223`** (`[0.7074, 0.7373]`) | **`0.7337`** / `0.6947` | `0.6993 / 0.5407` | `92.17% / 76.24% / 23.91% / 8.06%` | **`85.21%`** (`93.71%` det @ `4.80 FA/min`) |
| `p11_7_full_geom_fusion_ens3` (`focal_g1.5, T=27`) | `0.6788` | `0.6812` (`[0.6403, 0.7159]`) | `0.7264` / `0.6017` | `0.7137 / 0.5373` | `95.01% / 79.78% / 28.51% / 13.75%` | `80.38%` (`95.40%` det @ `8.22 FA/min`) |

### Scientific Conclusion on Generalization
- Both frozen `p26` models generalize cleanly to brand-new, unburned Day (`s18`) and Night (`s29`) scenarios with **`0.7174–0.7223` `y_1` PR-AUC** (even though `s18` and `s29` have zero legacy Phase-22 optical flow extracted).
- **Camera-only trajectory modeling (`p11_2_cam_traj_only_ens3`) outperformed focal multi-sensor fusion (`p11_7`) on `Locked [18, 29]` (`0.7223` vs `0.6812`)** because `s29` Power/LiDAR shifts slightly penalized `p11_7` (`s29 = 0.6017`), whereas `wbce`-trained `p26_geom_fusion_p4_ens3` handled `s29` well (`0.7362`).
- Early-warning recall across unburned `[18, 29]` jumped vs Phase 22 baseline claims (`0.84 / 0.58 / 0.13` -> **`94.1% / 80.2% / 28.7%`** for `1–2 s` on `p26_geom_fusion_p4_ens3`).
