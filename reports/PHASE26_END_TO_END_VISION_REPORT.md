# Phase 26 End-to-End Pixel CNN Report (`PHASE26_END_TO_END_VISION_REPORT.md`)

**Sources:** `../scripts/phase26_phase5_end2end_cnn.py`, `../results/real_data/phase26/phase5_cnn/phase5_cnn_results.json`, and `PHASE26_MODEL_COMPARISON.csv`.

---

## 1. Motivation & Experimental Setup

Prior to Phase 26, no end-to-end pixel CNN baseline (à la Charan & Alkhateeb 2022) had been trained on `multimodal_6_scenarios_v2` (Train `[17, 25]`, Val `[20, 28]`, Test `[21, 24]`). We trained 4 ImageNet-pretrained pixel architectures on extracted RGB crops/frames (`effnet_b0_whole`, `effnet_b0_los_crop`, `effnet_b0_multiframe_los` over `T = 5` frames, and `resnet18_los_crop` over 3 seeds) with the exact same class balance, validation-selected early stopping, and Val Platt calibration as our trajectory models.

---

## 2. Quantitative Results (Negative Result)

| Model | Backbone / Input | Seed(s) | Val `y_0.5` | Val `y_1` | Val `y_2` | Test `y_0.5` | Test `y_1` | Test `y_2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `effnet_b0_whole` | `efficientnet_b0` full RGB | 0 | 0.1221 | 0.1647 | 0.1943 | 0.3941 | 0.3034 | 0.2598 |
| `effnet_b0_los_crop` | `efficientnet_b0` LOS crop | 0 | 0.1943 | 0.1768 | 0.1987 | 0.2487 | 0.1876 | 0.1946 |
| `effnet_b0_multiframe_los` | `efficientnet_b0` `T=5` crops | 0 | 0.2412 | 0.1695 | 0.1975 | 0.3164 | 0.2228 | 0.2010 |
| `resnet18_los_crop` (`s0`) | `resnet18` LOS crop | 0 | **0.2817** | 0.1985 | 0.1995 | 0.1163 | 0.1043 | 0.1409 |
| `resnet18_los_crop` (`s1`) | `resnet18` LOS crop | 1 | 0.2605 | **0.2088** | **0.2226** | 0.1744 | 0.1679 | 0.1852 |
| `resnet18_los_crop` (`s2`) | `resnet18` LOS crop | 2 | 0.2266 | 0.1839 | 0.2026 | 0.1928 | 0.1569 | 0.1923 |
| **3-seed ResNet-18 mean** | `resnet18_los_crop` | 0–2 | `0.2563` | `0.1971` | `0.2082` | `0.1612` | `0.1430` | `0.1728` |
| **Phase 26 Trajectory Champion** (`p26_geom_fusion_p4_ens3`) | Causal Tracks + LOS (`0.11M` params) | 0–2 | **0.6828** | **0.6640** | **0.5019** | **0.7782** | **0.7381** | **0.5583** |

---

## 3. Diagnosis: Why Raw End-to-End CNNs Fail Here

1. **Extreme cross-scenario appearance overfitting:** With only `2` training street scenes (`s17` Day + `s25` Night), a 4–11M-parameter pixel CNN memorizes background road textures, lighting, and camera pose instead of physical approaching-object kinematics. Consequently, Val `y_1` stalls at `0.16–0.21` and Test `y_1` collapses to **`0.10–0.30`** (roughly `0.44–0.59` PR-AUC *worse* than `p26_geom_fusion_p4_ens3`).
2. **Pre-extracted detector abstractions generalize across scenes:** Replacing raw pixels with `yolov8s` semantic detections + DeepSORT/ByteTrack kinematics + normalized 2D LOS corridor geometry discards background appearance while preserving invariant motion physics—achieving **`0.717–0.738`** on unseen `s21, s24, s18, s29`.
3. **Decision:** Retained strictly as an honest negative baseline (`PHASE26_MODEL_COMPARISON.csv`); temporary 15 GB RGB crop caches were deleted after recording results.
