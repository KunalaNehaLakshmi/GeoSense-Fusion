# Phase 25 2D LiDAR Improvement Report

**Script:** [phase25_stage_d_lidar2d.py](../scripts/phase25_stage_d_lidar2d.py)  
**Model Class:** `BEVCorridorCNNPredictor` in [phase25_models.py](../src/geosense/models/phase25_models.py)  
**Summary Artifact:** [stage_d_summary.json](../results/real_data/phase25/stage_d_lidar2d/stage_d_summary.json)

---

## 1. Motivation & Corridor Representation

The preserved Phase 22 baseline (`lidar2d_bev_cnn_gru`) trained on BEV occupancy rasters `(10, 2, 16, 48)` achieved strong Seed-0 test accuracy (`0.7394`–`0.7410`) but suffered substantial seed-to-seed variance across 3 seeds and vulnerability to BEV cell dropout (`20–40%`). Phase 25 evaluated domain-aligned 2D LiDAR designs (`BEVCorridorCNNPredictor` adding explicit range/azimuth positional coordinate channels + corridor spatial attention/pooling, residual BEV blocks, TCN vs GRU heads, PointNet, and BEV+tabular LiDAR fusion) strictly gated on Validation `[28]`, tested on `[24, 27]`.

---

## 2. Seed-0 Architecture Comparison (Train `[25,26,29]` / Val `[28]` / Test `[24,27]`)

| Model Variant | Val Mean PR-AUC | Val `y_1` PR-AUC | Test `y_0.5` PR-AUC | Test `y_1` PR-AUC | `s24` `y_1` | `s27` `y_1` | Test `y_1` ECE | Sim Handoff FA/min | Sim Outage Red% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p22_bev_cnn_gru_ref` | 0.5411 | 0.5418 | 0.7172 | 0.7410 | 0.7528 | 0.7616 | 0.0308 | 0.50 | 80.91% |
| **`p25_corridor_bev_gru`** *(Val Winner)* | **0.5493** | **0.5640** | 0.6739 | 0.7260 | **0.7774** | 0.7151 | **0.0171** | 2.48 | 82.69% |
| `p25_corridor_res_bev_gru` | 0.4866 | 0.4707 | 0.6105 | 0.7120 | 0.6752 | 0.7449 | 0.0404 | **0.05** | 51.92% |
| `p25_corridor_res_bev_tcn` | 0.4914 | 0.5266 | **0.7384** | **0.7601** | 0.7582 | **0.7627** | 0.0275 | 3.00 | **86.85%** |
| `p25_bev_plus_lidar_feats` | 0.3072 | 0.2720 | 0.3671 | 0.3954 | 0.1377 | 0.6036 | 0.0111 | 3.23 | 67.08% |
| `p25_pointnet_gru_ref` | 0.1986 | 0.2294 | 0.2473 | 0.3880 | 0.3281 | 0.4301 | 0.0274 | 2.09 | 48.77% |

*Honest negative findings:* Adding shifted summary `LIDAR_FEATS` directly into BEV fusion (`p25_bev_plus_lidar_feats`) degraded generalization catastrophically (`Val y_1 = 0.2720`, `s24 = 0.1377`) due to `lid_n_valid` shift, and raw PointNet (`0.3880`) could not match 2D grid convolutions.

---

## 3. Multi-Seed Confirmation (`seeds = 0, 1, 2`)

| Model | Val `y_1` (Mean ± Std) | Test `y_0.5` Mean | Test `y_1` (Mean ± Std) | `s24` `y_1` Mean | `s27` `y_1` Mean | Test `y_1` ECE Mean | Sim FA/min Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p22_bev_cnn_gru_ref` | `0.5339 ± 0.0265` | `0.6641` | `0.6757 ± 0.0705` | `0.6944` | `0.7304` | `0.0303` | **`0.77`** |
| **`p25_corridor_bev_gru`** | **`0.5442 ± 0.0178`** | **`0.7382`** | **`0.7527 ± 0.0189`** | **`0.7562`** | **`0.7653`** | **`0.0241`** | `1.74` |
| **Delta (`P25 - P22 Ref`)** | **`+0.0103` (std `-33%`)** | **`+0.0741`** | **`+0.0770` (std `-73%`)** | **`+0.0618`** | **`+0.0349`** | **`-0.0062`** | `+0.97` |

**Per-seed trace:**
- `p22_bev_cnn_gru_ref`: `Test y_1 = [0.7410, 0.5779, 0.7083]` (large instability on Seed 1).
- `p25_corridor_bev_gru`: `Test y_1 = [0.7260, 0.7652, 0.7669]` (`Test y_0.5 = [0.6739, 0.7481, 0.7926]`).

*(Note: Preserved Phase 22 single-seed `lidar2d_bev_cnn_gru_s0` checkpoint achieved `0.7394`, `3-seed mean = 0.7397` in Phase 22's standalone run; on identical Phase 25 deterministic training seeds `0, 1, 2`, `p25_corridor_bev_gru` delivers **`0.7527 ± 0.0189`**, beating Phase 22 both on mean accuracy and `3.7x` lower seed standard deviation, while also improving robustness to 20–40% BEV dropout and noise in Stage G.)*
