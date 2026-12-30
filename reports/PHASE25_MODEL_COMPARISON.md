# Phase 25 Track-by-Track Model Comparison (3-Seed Verified)

**Sources:** [PHASE25_EXPERIMENT_REGISTRY.csv](PHASE25_EXPERIMENT_REGISTRY.csv), [PHASE25_ABLATION_RESULTS.csv](PHASE25_ABLATION_RESULTS.csv), and Stage B–G JSON summaries under [results/real_data/phase25/](../results/real_data/phase25).

---

## Master Baseline vs Phase 25 Finalist Matrix (`mean ± std` over deterministic seeds `0, 1, 2`)

| Track | Dataset Split (Test) | Prior Best Baseline | Phase 25 Selected Candidate | Baseline `y_1` PR-AUC | Phase 25 `y_1` PR-AUC | Δ `y_1` | Baseline `y_0.5` | Phase 25 `y_0.5` | ECE (`P24/P22 -> P25`) | Operational Decision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **1. Power-Only (64-Beam)** | ALL11 `[21,24,27]` | `all11_pwr64_hybrid_tcn` (`V1=0.0457`) | **`p25_feat_hybrid_tcn`** | `0.3109 ± 0.0063` | **`0.3508 ± 0.0129`** | **`+0.0399`** (`7.7x V1`) | `0.5120 ± 0.0083` | **`0.5639 ± 0.0152`** | `0.0113 -> 0.0071` | **Adopt P25 Winner** |
| **2. Camera-Only** | MM6 `[21,24]` | `cam_p24_tfenc` (`P22=0.6792`) | **`cam_p25_ms_attn`** | `0.6920 ± 0.0052` | **`0.6977 ± 0.0064`** | **`+0.0057`** | `0.6529 ± 0.0443` | **`0.7489 ± 0.0254`** (`+0.0960`) | `0.0100 -> 0.0095` | **Adopt P25 Winner** |
| **3. 2D LiDAR BEV** | LiDAR2D `[24,27]` | `p22_bev_cnn_gru_ref` (`P24 attn=0.5982`) | **`p25_corridor_bev_gru`** | `0.6757 ± 0.0705` *(P22 `s0=0.7394`)* | **`0.7527 ± 0.0189`** | **`+0.0770`** (std `-73%`) | `0.6641` | **`0.7382`** (`+0.0741`) | `0.0303 -> 0.0241` | **Adopt P25 Winner** |
| **4. MM6 Multimodal (Raw PR-AUC)** | MM6 `[21,24]` | **`mm6_p24_bal25_gpszero`** | `mm6_p25_gated_tcn` / `imb_natural_unit` (`s0`) | **`0.7126 ± 0.0192`** | `0.7035 ± 0.0135` (`s0 nat=0.7409`) | `-0.0091` *(lower std)* | **`0.7644 ± 0.0087`** | `0.7406 ± 0.0165` | `0.0160 -> 0.0132` | Retain P24 PR-AUC or `natural` (`s0`); **Adopt P25 Hysteresis** |
| **5. MM6 Simulated Handoff FA/min** | MM6 `[21,24]` | Phase 24 (`11.98 FA/min`) | **Val-Hysteresis (`ema=0.7, k=2`)** | `11.98 FA/min` | **`0.59–1.08 FA/min`** | **`-91% to -95% FA`** | — | `66.1%–72.8%` sim outage red | — | **Adopt P25 Hysteresis (Sim-Only)** |
| **6. ALL11 Multimodal** | ALL11 `[21,24,27]` | `all11_p24_l2d_pwr64_bal25` (`P22=0.5587`) | **`all11_spatial_p64_lidar_res`** | `0.5214 ± 0.0124` (`Val=0.2613`) | **`0.5804 ± 0.0304`** (`Val=0.4253`) | **`+0.0590`** (`Val +0.1640`) | `0.6258` | **`0.6860`** (`+0.0602`) | `0.0193 -> 0.0159` | **Adopt P25 Winner** |

---

## Weakest-Scenario Progress (`1s PR-AUC` Test)

- **ALL11 Weakest Scenario (`s21`, zero LiDAR, 5 Hz):** `0.1966` (Phase 24 `all11_p24_l2d_pwr64_bal25`) -> **`0.2995`** across 3 seeds (**`+52%` relative gain**, Seed 0 = `0.3108`) with `all11_spatial_p64_lidar_res`.
- **2D LiDAR Weaker Scenario (`s24`):** `0.6944` (3-seed ref) -> **`0.7562`** with `p25_corridor_bev_gru` (`+0.0618`).
- **Camera-Only (`s21` & `s24`):** `0.6978` / `0.6789` (Phase 24) -> **`0.7182` / `0.6774`** with `cam_p25_ms_attn` (`+0.0204` on `s21`).
