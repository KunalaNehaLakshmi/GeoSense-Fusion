# Phase 25 Camera-Only Improvement Report (MM6)

**Script:** [phase25_stage_c_camera.py](../scripts/phase25_stage_c_camera.py)  
**Feature Module:** `enrich_vision_p25_features` in [phase25_features.py](../src/geosense/data/phase25_features.py)  
**Summary Artifact:** [stage_c_summary.json](../results/real_data/phase25/stage_c_camera/stage_c_summary.json)

---

## 1. Visual Dynamics Engineering & Model Architecture Screening

To isolate pure vehicle approach trajectory dynamics from spurious static traffic density, `enrich_vision_p25_features` adds 15 causal geometric/motion features (`VISION_P25_ALL_EXTRA_COLS`: center-corridor overlap ratio, area expansion ratios, closing velocity vs tangential drift, flow divergence, inverse-area TTC inverse proxy, and track persistence/continuity).

### Seed-0 Screening on `multimodal_6_scenarios_v2` (Val `[20, 28]` -> Test `[21, 24]`)

| Candidate Model | Val `y_1` PR-AUC | Test `y_0.5` PR-AUC | Test `y_1` PR-AUC | Test `y_1` ROC-AUC | Test `y_1` F1 | Test `y_1` ECE | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cam_p24_tfenc_ref` (Baseline) | **0.6334** | 0.7041 | 0.6978 | 0.8573 | 0.7101 | 0.0116 | 37.65 |
| `cam_p25_feat_tfenc` | 0.5737 | 0.7416 | 0.6887 | 0.8434 | **0.7168** | 0.0069 | 61.40 |
| `cam_p25_tcn` | 0.5924 | 0.7540 | 0.6885 | 0.8517 | 0.6896 | **0.0045** | 26.03 |
| `cam_p25_cnn_gru` | 0.5940 | 0.7667 | 0.6945 | 0.8458 | 0.7123 | 0.0046 | 29.48 |
| **`cam_p25_ms_attn`** *(Val Mean Winner)* | 0.6108 | **0.7742** | **0.7048** | 0.8583 | 0.7130 | 0.0080 | 26.59 |
| `cam_p25_ms_res_tcn` | 0.5977 | 0.7106 | 0.6877 | **0.8635** | 0.6959 | 0.0082 | 43.65 |

`cam_p25_ms_attn` won overall Validation mean PR-AUC (`0.5764` across `[0.5s, 1s, 2s]` vs `0.5660` baseline), largely due to a huge gain on the short `0.5s` onset horizon.

---

## 2. 3-Seed Confirmation (`seeds = 0, 1, 2`)

| Model | Val `y_1` PR-AUC | Test `y_0.5` PR-AUC | Test `y_1` PR-AUC | Test `y_2` PR-AUC | Test `y_1` ROC-AUC | Test `y_1` F1 | Test `y_1` ECE | `s21` / `s24` (`y_1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 22 `mm6_camera_only` (`s0`) | — | — | `0.6792` | — | — | — | — | — |
| Phase 24 `cam_p24_tfenc` | `0.6208 ± 0.0100` | `0.6529 ± 0.0443` | `0.6920 ± 0.0052` | `0.5259 ± 0.0074` | `0.8535 ± 0.0037` | `0.7051 ± 0.0072` | `0.0100` | `0.6978` / `0.6789` |
| **Phase 25 `cam_p25_ms_attn`** | **`0.6076 ± 0.0036`** | **`0.7489 ± 0.0254`** | **`0.6977 ± 0.0064`** | **`0.5282 ± 0.0021`** | **`0.8573 ± 0.0008`** | **`0.7159 ± 0.0022`** | **`0.0095 ± 0.0011`** | **`0.7182` / `0.6774`** |

**Key Improvement:** While `1s` PR-AUC improved modestly (`0.6920 -> 0.6977`, `+0.0204` on `s21`), **`0.5s` onset PR-AUC jumped `+0.0960` (`0.6529 -> 0.7489`)**, F1 improved (`0.7051 -> 0.7159`) with 3x lower seed variance, and ECE remained `< 0.01`.

---

## 3. Blockage Onset vs Static Traffic Density & Tracker Ablation

1. **Onset vs Static Density Diagnostic (`stage_c_summary.json`):**
   - Across **all test frames**, raw `yolo_n_det` PR-AUC = `0.2325` and `yolo_center_occ` PR-AUC = `0.1111` vs `cam_p25_ms_attn = 0.7048`.
   - Crucially, **conditioned strictly on frames where vehicles are already present** (`n = 9,412` rows, `25.08%` positive rate): `yolo_n_det = 0.2925`, `yolo_center_occ = 0.2468`, whereas **`cam_p25_ms_attn = 0.9006` PR-AUC**. This proves the temporal multi-scale camera model predicts *trajectory intersection timing*, not raw vehicle presence.
2. **ByteTrack (`conf=0.15`) vs DeepSORT (`conf=0.25`) on `s21` (`3,000` frames):**
   - DeepSORT (`conf=0.25`): `active_track_rate = 0.3847`, `nonzero_vel_rate = 0.3657`, chronological `s21` downstream linear AP = **`0.3239`**.
   - ByteTrack (`conf=0.15`): `active_track_rate = 0.4747`, `nonzero_vel_rate = 0.4560`, chronological `s21` downstream linear AP = **`0.2571`**.
   - **Honest Negative Result:** Lowering confidence under ByteTrack recovers more partial tracks (`+0.090` track rate) but introduces low-confidence background noise that degrades downstream blockage AP by `-0.0668`. DeepSORT at `conf=0.25` was retained.
