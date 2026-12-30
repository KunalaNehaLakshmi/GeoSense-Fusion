# Phase 24 Camera Feature & Pre-Blockage Tracking Audit Report

## 1. Pre-Blockage Missed Detection & Track Loss Diagnosis
Auditing all `6` multimodal scenarios (`s17, s20, s21, s24, s25, s28`) strictly within the critical pre-blockage lead window (`blocked == 0 & y_1 == 1`) revealed two concrete perception bottlenecks in `scripts/extract_real_vision_features.py`:

| Scenario | Pre-1s Frames | Missed YOLO Det% (`yolo_n_det==0`) | Missed DeepSORT Track% (`trk_n_active==0`) | Non-Zero Velocity Rate | Frame Rate (`Hz`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `s17` (Train) | 3,920 | 14.31% | **35.41%** | 45.15% | 12.05 Hz |
| `s25` (Train) | 4,501 | **39.57%** | **79.69%** | 6.55% | 9.01 Hz |
| `s20` (Val) | 3,969 | **28.52%** | **82.39%** | 9.67% | 6.02 Hz |
| `s28` (Val) | 3,190 | **28.24%** | **70.97%** | 9.72% | 9.01 Hz |
| `s21` (Test) | 1,627 | 16.47% | **68.35%** | 23.79% | 5.00 Hz |
| `s24` (Test) | 1,528 | **34.42%** | **78.66%** | 6.48% | 9.01 Hz |

**Root Causes:**
1. **`DeepSORTTracker(min_hits=2)` + `conf=0.25` + `IMREAD_REDUCED_COLOR_2` Drops Fast/Small Vehicles:** Even when YOLO detected an approaching blocker, DeepSORT failed to confirm tracks across consecutive `5–9 Hz` frames (`70–82%` missed tracks in `s20, s24, s25, s28`), zeroing out `trk_center_vx`, `trk_center_vy`, and `trk_center_closing` (`90–93%` zero velocity!).
2. **Per-Frame Velocities Instead of Per-Second (`dt_s`-Normalized) Rates:** Velocities in `s21` (`5 Hz`) and `s20` (`6 Hz`) appeared `2.0–2.4x` larger per frame than in `s17` (`12 Hz`).

## 2. Live Pre-Blockage Detector & Tracker Audit (`s20` Validation, Experiment 5A)
Measured directly on `1,200` contiguous `s20` frames (`65` pre-1s frames) in `scripts/phase24_exp4b_5_lidar2d_and_camera.py`:

| Config | Pre-1s Det Recall | Pre-0.5s Det Recall | Pre-1s Active Track Rate | Pre-1s Velocity Rate | Track Continuity | Raw Center-Occ AP (`y_1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `imgsz=416, conf=0.25, deepsort` (Baseline) | 0.9846 | 1.0000 | **0.1846** | **0.0462** | 2.33 | 0.1128 |
| `imgsz=416, conf=0.15, bytetrack` | 0.9846 | 1.0000 | **0.9846** (**5.3x**) | **0.8462** (**18.3x**) | **3.46** | 0.1160 |
| `imgsz=640, conf=0.15, bytetrack` | **1.0000** | 1.0000 | **1.0000** | **0.8923** | 2.37 | **0.1176** |

## 3. Causal Continuity Features & Sequence Model Upgrade (`MM6`, Experiment 5B)
Adding strictly causal `VISION_P24_EXTRA_COLS` (`vis_vx_per_s`, `vis_vy_per_s`, `vis_closing_per_s`, `vis_flow_center_per_s`, `vis_occ_ema3`, `vis_area_ema3`, `vis_det_persistence5`, `vis_corridor_hazard` normalized on Train ONLY) with sequence modeling:

| Camera-Only Model | Val `y_1` PR-AUC | Test `y_1` PR-AUC | `s21 y_1` | `s24 y_1` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `mm6_camera_only` (Phase 22 Ref) | — | 0.6792 | — | — | Saved Phase 22 baseline |
| `cam_v2_gru_base` (Seed 0) | 0.5987 | 0.6816 | 0.6648 | 0.6804 | Unnormalized frame deltas |
| `cam_p24_gru` (Seed 0) | 0.6097 | 0.6897 | 0.6849 | 0.6816 | +Causal `dt`-norm + EMA persistence |
| `cam_p24_tcn` (Seed 0) | 0.6087 | **0.6985** | **0.7039** | 0.6827 | Causal TCN sequence head |
| **`cam_p24_transformer` (`tf_enc`, Seed 0)** | **0.6344** | **0.6982** | 0.6999 | **0.6841** | **Val Winner (`+0.0357` over base)** |
| `cam_p24_gru_foc1` (Seed 0) | 0.6166 | 0.6927 | 0.6970 | 0.6831 | Focal gamma 1.0 |

### Multi-Seed Confirmation (`cam_p24_tfenc`, Seeds 0, 1, 2)
- **Val `y_1` PR-AUC:** `0.6208 ± 0.0100` (`0.6334, 0.6203, 0.6088`)
- **Test `y_1` PR-AUC:** **`0.6920 ± 0.0052`** (`0.6982, 0.6925, 0.6854`) — every single seed beats Phase 22 `0.6792` cleanly (`+0.0128` mean gain; `s21 = 0.6978 ± 0.0013`, `s24 = 0.6789 ± 0.0038`, `F1 = 0.7051`, `ECE = 0.0100`).
- **Remaining Opportunity:** Full ByteTrack `conf=0.15` re-extraction across all 336k `MM6` frames (`~25–30 min`) was left cleanly documented rather than over-rewriting existing `vision_s*.pkl` caches so backwards compatibility is preserved.
