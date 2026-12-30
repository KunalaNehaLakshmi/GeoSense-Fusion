# Phase 24 Final Improvement & Reproducibility Report

## 1. Mission & Strict Reproducibility Discipline
Phase 24 diagnosed the root causes of weak generalization and poor standalone Power/GPS/Camera performance in GeoSense-Fusion, applied controlled single-factor experiments strictly evaluated on Validation splits (`[20, 28]` for `MM6` / `ALL11`, `[28]` for `LiDAR2D`), verified winners across `3` seeds (`0, 1, 2`), and preserved all Phase 21, Phase 22, and Phase 23 checkpoints and outputs untouched (`p22_preserved_all_ok = True` verified across all `6` Phase 22 checkpoint SHA256 hashes).

## 2. Headline Improvements Verified Across 3 Seeds

| Track | Baseline (`y_1` Test PR-AUC) | Phase 24 Retained Model (`3-Seed Mean +/- Std`) | Gain | Key Causal Fix Applied |
| :--- | :--- | :--- | :---: | :--- |
| **`ALL11` Power-Only (`11` scenarios)** | `power_gru` V1 `0.0457` / P22 `0.1583` / `all11_pwr14 0.1779` | **`all11_pwr64_hybrid_tcn`** = **`0.3109 +/- 0.0063`** (`y_0.5 = 0.5120 +/- 0.0083`, `ECE = 0.0113`) | **+0.1526** (**6.8x V1 / 2.0x P22**) | Extracted genuine `896,627` 64-beam scans + causal log-relative attenuation + NaN beam mask + `/s` slope |
| **`MM6` Camera-Only (`[21, 24]`)** | `mm6_camera_only` `0.6792` | **`cam_p24_tfenc`** = **`0.6920 +/- 0.0052`** (`F1 = 0.7051`, `ECE = 0.0100`, `s21 = 0.6978`, `s24 = 0.6789`) | **+0.0128** (`+0.0357` Val) | `dt_s`-normalized `/s` velocities + causal EMA persistence + `tf_enc` causal Transformer |
| **`MM6` Multimodal (`[21, 24]`)** | `mm6_all_gated_tcn_d48` `0.7053 +/- 0.0241` | **`mm6_p24_bal25_gpszero`** = **`0.7126 +/- 0.0192`** (`y_0.5 = 0.7644 +/- 0.0087`, `FA/min = 4.78`, `76.34%` outage cut) | **+0.0073** (-20% std) | `ClassBalancedBatchSampler(0.25)` + zeroed static zero-span GPS |
| **`2D LiDAR` (`[24, 27]`)** | `lidar2d_bev_cnn_gru` **`0.7397 +/- 0.0229`** | Baseline **retained** (`l2d_bev_attn_gru` rejected: `0.5982 +/- 0.0560`) | Preserved | Rejected unstable single-seed attention variant under Section J 3-seed gate |

## 3. Multi-Seed Checkpoint & Confidence Interval Registry (`results/real_data/phase24/finalists/`)

| Model | Seed | `Val y_1` | `Test y_1` (20-Block Bootstrap 95% CI) | Reload `max_abs_diff` | Checkpoint SHA256 Prefix (`16` hex) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `mm6_p24_bal25_gpszero` | 0 | 0.6418 | 0.6872 (`[0.6377, 0.7431]`) | `0.0` | `6f32546f555f8486` |
| `mm6_p24_bal25_gpszero` | 1 | 0.6346 | 0.7170 (`[0.6800, 0.7597]`) | `0.0` | `d0288512d28dc1b1` |
| `mm6_p24_bal25_gpszero` | 2 | 0.6356 | 0.7337 (`[0.6964, 0.7729]`) | `0.0` | `6d3c32b0211a2d35` |
| `cam_p24_tfenc` | 0 | 0.6334 | 0.6982 (`[0.6748, 0.7233]`) | — | `45dbcb791876b695` |
| `cam_p24_tfenc` | 1 | 0.6203 | 0.6925 (`[0.6678, 0.7144]`) | — | `bdaf4f12734e1864` |
| `cam_p24_tfenc` | 2 | 0.6088 | 0.6854 (`[0.6613, 0.7090]`) | — | `d01d862ca3baf23f` |
| `all11_pwr64_hybrid_tcn` | 0 | 0.3213 | 0.3197 (`[0.2944, 0.3507]`) | `0.0` | `eb8242077d8e03b3` |
| `all11_pwr64_hybrid_tcn` | 1 | 0.3247 | 0.3049 (`[0.2782, 0.3371]`) | `0.0` | `51a0f220dfc879e1` |
| `all11_pwr64_hybrid_tcn` | 2 | 0.3184 | 0.3082 (`[0.2835, 0.3382]`) | `0.0` | `9f2cc6a9850cb823` |

## 4. What Improved vs What Failed (Honest Experimental Record)
1. **Improved & Retained:**
   - Full `64`-beam mmWave extraction + strictly causal relative attenuation + beam-mask channel (`ALL11` Power-only `0.1583 -> 0.3109`, `MM6` Power-only Val `0.0894 -> 0.2577`).
   - `ClassBalancedBatchSampler(0.25)` over fixed high `pos_weight=20–36` (`MM6` single-seed `Val 0.6406 -> 0.6535`, `FA/min 3.91 -> 2.46`, `ECE = 0.0095`).
   - Zeroing static `GPS_FEATS` inside `GatedFusion` on stationary Tx/Rx blockage deployments (`MM6 Val 0.6377 -> 0.6506`, removing `s21/s24 ROC=0.50` deployment shortcut).
   - `dt_s`-normalized vision velocities + EMA persistence + causal `tf_enc` Transformer (`MM6` Camera-only `0.6792 -> 0.6920 ± 0.0052`).
   - Increasing real training scenario diversity from `2` to `6` scenarios (`+48.7%` to `+58.9%` Val PR-AUC gain in Exp 1).
2. **Tested & Rejected / Did Not Generalize:**
   - **Stride subsampling (`stride=3, 5`)**: Lost onset timing precision (`Val 0.6406 -> 0.6351`).
   - **`PolarCNN2DLidar`**: Collapsed on `s24` (`0.0862`) due to `7.2x` higher SCR clutter density (`37.76 FA/min`).
   - **`l2d_bev_attn_gru`**: Single-seed `0.6353` Val collapsed on seeds 1–2 (`0.2917, 0.3296`, `Test 0.5982 ± 0.0560`).
   - **`all11_p24_l2d_pwr64_bal25`**: Test `s24` jumped (`0.3641 -> 0.4660`) and `s27` reached `0.7131`, but Val `[20, 28]` had high seed variance (`0.2613 ± 0.0310`) when LiDAR is absent in `s20`.
   - **MoE / Cross-Attention fusion on 2 train scenarios**: Overfit `MM6` Validation (`0.53–0.55` vs Gated-TCN `0.63–0.65`).

## 5. Verification & Delivered Artifacts
- **Code & Tests:** `src/geosense/data/phase24_features.py`, `src/geosense/models/phase24_models.py`, `tests/test_phase24_regressions.py`; full suite verified with **`85 passed`** (`80` existing + `5` Phase 24 causality/invariance/edge-case tests).
- **Phase 24 Deliverables (`reports/`):** `PHASE24_ROOT_CAUSE_ANALYSIS.md`, `PHASE24_CLASS_IMBALANCE_REPORT.md`, `PHASE24_POWER_FEATURE_REPORT.md`, `PHASE24_GEOMETRY_FEATURE_REPORT.md`, `PHASE24_CAMERA_FEATURE_REPORT.md`, `PHASE24_OVERFITTING_REPORT.md`, `PHASE24_ABLATION_RESULTS.csv` (`76` rows), `PHASE24_MODEL_COMPARISON_REPORT.md`, `PHASE24_FINAL_IMPROVEMENT_REPORT.md`.
