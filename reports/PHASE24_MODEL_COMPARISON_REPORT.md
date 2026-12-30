# Phase 24 Model Comparison Report

## 1. End-to-End Track Comparison (3-Seed Verified Averages)

| Benchmark Track | Baseline Model (`y_1` Test PR-AUC) | Phase 24 Candidate (`y_1` Test PR-AUC) | Delta (`y_1`) | `y_0.5` PR-AUC | `y_2` PR-AUC | `ECE (y_1)` | Retention Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`MM6` Multimodal** | `mm6_all_gated_tcn_d48` (**0.7053 ± 0.0241**) | `mm6_p24_bal25_gpszero` (**0.7126 ± 0.0192**) | **+0.0073** | **0.7644 ± 0.0087** | **0.5030 ± 0.0242** | 0.0160 | **RETAINED** (higher mean, lower std, Val-tuned handoff `FA/min=4.78`, `76.34%` outage cut) |
| **`MM6` Camera-Only** | `mm6_camera_only` (**0.6792**, s0) | `cam_p24_tfenc` (**0.6920 ± 0.0052**) | **+0.0128** | 0.6529 ± 0.0443 | **0.5259 ± 0.0074** | **0.0100** | **RETAINED** (every seed beats baseline; tight std) |
| **`ALL11` Power-Only** | `power_gru` V1 `0.0457` / P22 `0.1583` (`all11_pwr14 0.1779`) | **`all11_pwr64_hybrid_tcn`** (**0.3109 ± 0.0063**) | **+0.1526** (+96% vs P22) | **0.5120 ± 0.0083** | **0.2513 ± 0.0050** | **0.0113** | **RETAINED** (monumental 2x/6.8x verified gain across `s21/s24/s27`) |
| **`ALL11` Sensor Fusion** | `all11_lidar2d_power_gps` (`0.5587` P22 / `0.5082` matched) | `all11_p24_l2d_pwr64_bal25` (**0.5214 ± 0.0124**) | +0.0132 vs matched (mixed Val) | **0.6258 ± 0.0166** | 0.4009 ± 0.0184 | 0.0193 | **MIXED** (`s24: 0.364->0.466`, `s27: 0.676->0.713`, Val unstable) |
| **`2D LiDAR` Standalone** | **`lidar2d_bev_cnn_gru`** (**0.7397 ± 0.0229**) | `l2d_bev_attn_gru` (`0.5982 ± 0.0560`) | -0.1415 | `BEV CNN-GRU`: **0.8034** (P22) | — | 0.0236 | **BASELINE RETAINED** (`Attn` rejected by 3-seed gate) |

## 2. Per-Scenario Breakdown Across Test Scenarios (`y_1` PR-AUC, 3-Seed Means)

| Model | `s21` (`0%` LiDAR, `5 Hz`) | `s24` (`100%` LiDAR, Dense SCR) | `s27` (`100%` LiDAR, Sparse SCR) |
| :--- | :---: | :---: | :---: |
| `mm6_p24_bal25_gpszero` | **0.7203 ± 0.0037** | **0.7304 ± 0.0276** | — |
| `cam_p24_tfenc` | 0.6978 ± 0.0013 | 0.6789 ± 0.0038 | — |
| `all11_pwr64_hybrid_tcn` (Power only) | **0.2637 ± 0.0068** | **0.2783 ± 0.0067** | **0.3540 ± 0.0032** |
| `all11_p24_l2d_pwr64_bal25` (Sensor) | 0.1966 ± 0.0082 | 0.4660 ± 0.0337 | 0.7131 ± 0.0188 |
| `lidar2d_bev_cnn_gru` (Seed 0 repro) | — | **0.7528** | **0.7616** |

## 3. Calibration & Decision-Level Summary
- Every Phase 24 finalist uses **strict Validation-only Platt scaling** and maintains low probability calibration error (`ECE = 0.0039–0.0193` across `0.5s` and `1.0s` horizons).
- On `mm6_p24_bal25_gpszero`, tuning the handoff risk threshold strictly on Validation (`0.50–0.60` vs using raw F1 threshold) cuts Test false alarms from `11.98 FA/min` down to **`4.78 FA/min`** (`3.47–3.51 FA/min` on seeds 1–2) while maintaining **`84.91%` event detection rate** and **`76.34%` proactive outage reduction**.
