# Phase 25 Power-Only 64-Beam Improvement Report (ALL11)

**Script:** [phase25_stage_b_power.py](../scripts/phase25_stage_b_power.py)  
**Feature Module:** `compute_causal_power64_p25` in [phase25_features.py](../src/geosense/data/phase25_features.py)  
**Summary Artifact:** [stage_b_summary.json](../results/real_data/phase25/stage_b_power/stage_b_summary.json)

---

## 1. Domain-Informed Causal Feature Engineering

Building strictly causally at time `t` from the 64-beam mmWave received-power matrix (`pwr64`, no future frames, per-episode boundary resets), Phase 25 expanded:
- **Beam sequence tensor (`5` channels x `64` beams):** `[log_p_z, diff_t1, diff_t5, spatial_grad_b, roll_mean5_rel]`
- **`POWER64_P25_COLS` (`25` scalar features):** 17 Phase 24 power/attenuation/diffraction stats **plus 8 new causal physics features**: `p64_snr_proxy`, `p64_peak_beam_delta`, `p64_beam_entropy`, `p64_top3_conc`, `p64_side_lobe_ratio`, `p64_d2_atten`, `p64_pre_drop_ripple`, and `p64_active_frac`.

All regressions and causal/anti-leakage invariants passed (`tests/test_phase25_regressions.py`).

---

## 2. Seed-0 Validation-Gated Model & Feature Screen (ALL11)

Split: Train `[17, 18, 19, 25, 26, 29]`, Validation `[20, 28]` (model selection only), Test `[21, 24, 27]` (held out).

| Model Variant | Config | Val `y_1` PR-AUC | Test `y_0.5` PR-AUC | Test `y_1` PR-AUC | Test `y_1` ROC-AUC | Test `y_1` F1 | Test `y_1` ECE | Runtime (s) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p24_hybrid_tcn_ref` | 2ch seq, 17 eng | 0.3279 | 0.5318 | 0.3239 | 0.6920 | 0.3393 | 0.0095 | 444.52 | 1,663.3 |
| **`p25_feat_hybrid_tcn`** *(Val Winner)* | **5ch seq, 25 eng** | **0.3610** | **0.5819** | **0.3645** | **0.7234** | **0.3704** | **0.0073** | **433.60** | **1,671.0** |
| `p25_res_dilated_cnn_tcn` | 5ch seq, 25 eng | 0.3429 | 0.5228 | 0.3227 | 0.7047 | 0.3295 | 0.0074 | 407.37 | 1,877.1 |
| `p25_per_beam_temp_cnn` | 5ch seq, 25 eng | 0.3157 | 0.5453 | 0.3421 | 0.7028 | 0.3587 | 0.0078 | 583.15 | 3,491.4 |
| `p25_beam_group_attn_tcn` | 5ch seq, 25 eng | 0.2942 | 0.4476 | 0.2740 | 0.6565 | 0.2673 | 0.0127 | 168.59 | 1,279.7 |
| `p25_res_cnn_ssm` | 5ch seq, 25 eng | 0.3663* | 0.5617 | 0.3482 | 0.7099 | 0.3662 | 0.0035 | 524.35 | 3,382.4 |

*\*`p25_feat_hybrid_tcn` won overall mean Validation PR-AUC across all 3 horizons (`0.3887` vs `0.3827` for `p25_res_cnn_ssm`), and was strictly selected by Validation before checking Test.*

---

## 3. Multi-Seed Verification (`seeds = 0, 1, 2`)

| Track / Model | Val `y_1` (Mean ± Std) | Test `y_0.5` PR-AUC | Test `y_1` PR-AUC | Test `y_2` PR-AUC | Test `y_1` ROC-AUC | Test `y_1` ECE | `s21` / `s24` / `s27` (`y_1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Early Tabular V1 Baseline | — | — | `0.0457` | — | — | — | — |
| Phase 24 (`all11_pwr64_hybrid_tcn`) | `0.3215 ± 0.0026` | `0.5120 ± 0.0083` | `0.3109 ± 0.0063` | `0.2513 ± 0.0050` | `0.6815 ± 0.0065` | `0.0113` | `0.2637` / `0.2783` / `0.3540` |
| **Phase 25 (`p25_feat_hybrid_tcn`)** | **`0.3553`** | **`0.5639 ± 0.0152`** | **`0.3508 ± 0.0129`** | **`0.2782 ± 0.0116`** | **`0.7093 ± 0.0109`** | **`0.0071`** | **`0.2660` / `0.3195` / `0.3979`** |
| **Gain vs Phase 24 (Absolute)** | **`+0.0338`** | **`+0.0519`** | **`+0.0399`** | **`+0.0269`** | **`+0.0278`** | **`-0.0042`** | **`+0.0023` / `+0.0412` / `+0.0439`** |

**Conclusion:** Causal multi-scale spatial+temporal 64-beam feature engineering (`p25_feat_hybrid_tcn`) yields a consistent **`+0.0399`** `1s` PR-AUC and **`+0.0519`** `0.5s` PR-AUC improvement over the strong Phase 24 64-beam baseline (**`7.68x`** the early `0.0457` baseline) while cutting calibration ECE from `0.0113` to **`0.0071`** with virtually identical compute (`~433s`, `1.67 GB` VRAM) and `reload_diff = 0.0`.
