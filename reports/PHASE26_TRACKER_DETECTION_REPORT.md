# Phase 26 Object Detection & Tracker Report (`PHASE26_TRACKER_DETECTION_REPORT.md`)

**Sources:** `../results/real_data/phase0/detector_audit.json`, `../results/real_data/phase26/object_cache/extraction_meta.json`, `../results/real_data/phase26/phase2_3_4/phase2_3_4_results.json`.

---

## 1. Detector Upgrade: `yolov8n @ 320` -> `yolov8s @ 416` (`conf = 0.20`)

Phase 0.5 (`detector_audit.json`) proved that `yolov8n @ 320` missed **`97.25%` of Night ground-truth vehicles** (`2.75%` Night recall, `98.4%` zero-track night frames), causing `64.51%` of all downstream misses.

In Phase 26, we ran full-frame extraction once with `artifacts/yolo/yolov8s.pt` (`sha256[:16] = 1f47a78bf100391c`, `imgsz = 416`, `conf = 0.20`, classes `{0,1,2,3,5,7}`) across all `556,627` MM6 Dev/Test and Locked Holdout frames:

| Split & Scenario | Frames | Total Detections | Throughput | Light Condition |
|---|---:|---:|---:|---|
| Train `s17` | 70,000 | 65,624 | 75.8 fps | Day |
| Train `s25` | 78,549 | 9,985 | 120.1 fps | Night / Mixed |
| Val `s20` | 64,254 | 40,881 | 73.5 fps | Day |
| Val `s28` | 63,824 | 19,408 | 126.5 fps | Night / Low-light |
| Test `s21` | 20,000 | 9,523 | 85.2 fps | Day |
| Test `s24` | 40,000 | 3,809 | 74.8 fps | Night |
| Locked Holdout `s18` (extracted post-freeze) | 120,000 | 65,856 | 207.3 fps | Day |
| Locked Holdout `s29` (extracted post-freeze) | 100,000 | 17,510 | 220.7 fps | Night |
| **Total** | **556,627** | **232,596** | — | — |

Zero-track frames dropped on Day `s17` to `33.85%` (vs prior missingness), while Night long-range sparse scenarios (`s24`, `s25`) still exhibit `95.0–96.5%` zero-track frames at far distances—explaining why fallback optical flow & dense motion statistics remain essential at night.

---

## 2. Controlled Multi-Object Tracker Comparison (`T = 10`, `GeomAwareTrajectoryTCN`)

We compared three causal tracking configurations on the **exact same `yolov8s @ 416` detection cache** (`phase2_3_4_results.json`), fixing the pre-existing tuple-unpacking bug (`ByteTracker.update()` returned `(tracks, stats)`) and setting `best_tracker` exclusively by **Validation `y_1` & mean PR-AUC**:

| Tracker Tag | Config | `s17` Unique Tracks | `s17` Mean Len (frames) | `s17` Short Frag `<=3f` | Val `y_1` PR-AUC | Val Mean PR-AUC | Test `y_1` PR-AUC | Test `y_0.5 / y_2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ds20` (Selected)** | DeepSORT `iou>=0.20, max_age=3` | 2,543 | 21.72 | 80.68% | **`0.6250`** | **`0.5871`** | 0.6805 | `0.7326 / 0.5216` |
| `ds25` | DeepSORT `iou>=0.25, max_age=3` | 2,462 | 18.77 | 81.30% | 0.6157 | 0.5808 | 0.6955 | `0.7574 / 0.5222` |
| `bt20` | ByteTrack `high>=0.30, low>=0.12` | **1,388** | **42.73** | **52.47%** | 0.6215 | 0.5836 | **0.7191** | **`0.7791 / 0.5355`** |

### Key Honest Observations
1. **Tracker fragmentation trade-off:** `bt20` produced **`2.0x` longer tracks on `s17` (`42.73` vs `21.72` frames)** and cut `<=3`-frame fragments from `80.68%` to `52.47%`. It also had lower Val zero-track rate on `s20` (`59.02%` vs `67.79%`) and higher Test `y_1` (`0.7191` vs `0.6805`).
2. **Adherence to Val-only selection:** Because our frozen selection protocol chose the tracker strictly on Validation (`0.5871` vs `0.5836`), `ds20` was carried forward into Phase 3–4 without peering at Test `0.7191`. Track identity continuity remains a genuine low-cost upgrade lever (`bt20` tracks at `0.7191`) for future Validation-calibrated multi-scene work.
3. **Locked Holdout Extraction Difference:** When `[18, 29]` were extracted after freezing models (`enrich_yolo_trk_from_dets`), all `15` YOLO+DeepSORT+LOS summary columns plus `Power` and `LiDAR` were populated cleanly, while Phase 22 legacy Farneback optical-flow fields (`vis_flow_*`) remained zero-filled (`cam_ok = 0.0` fallback handled by modality masking). Even without optical flow, `p26_geom_fusion_p4_ens3` scored `0.7174` and `p11_2_cam_traj_only_ens3` scored `0.7223` `y_1` PR-AUC on `[18, 29]`.
