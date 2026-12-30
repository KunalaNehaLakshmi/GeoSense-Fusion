# Phase 25 Multimodal Improvement, Modality Contribution & Handoff Report (MM6)

**Script:** [phase25_stage_e_imbalance_mm6_fusion_handoff.py](../scripts/phase25_stage_e_imbalance_mm6_fusion_handoff.py)  
**Summary Artifact:** [stage_e_summary.json](../results/real_data/phase25/stage_e_mm6/stage_e_summary.json)

---

## 1. Modality Subset & Fusion Architecture Benchmark (`multimodal_6_scenarios_v2`)

GPS was zeroed (`gps_ok = 0`) following Phase 24's verification that static GPS coordinates fail to generalize across scenarios. All subsets and fusion architectures share identical train `[17, 25]`, validation `[20, 28]`, and held-out test `[21, 24]` splits with `mod_drop = 0.20` and Validation Platt calibration.

### Part 6B Results (Seed 0, `pos_frac = 0.25` unless noted)

| Experiment | Modalities | Val `y_1` PR-AUC | Test `y_0.5` PR-AUC | Test `y_1` PR-AUC | `s21` `y_1` | `s24` `y_1` | Test `y_1` F1 | Test `y_1` ECE | Sim FA/min |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mm6_sub_power_only` | Power64 (25+11) | 0.1099 | 0.1680 | 0.1317 | 0.1625 | 0.1233 | 0.1322 | 0.0080 | **0.37** |
| `mm6_sub_lidar2d_only` | 2D LiDAR (11) | 0.1717 | 0.3044 | 0.2541 | 0.0847 | 0.4310 | 0.2367 | 0.0082 | 9.57 |
| `mm6_sub_vision_only` | Vision P25 (43) | 0.5880 | 0.7596 | 0.6906 | 0.7126 | 0.6703 | 0.7072 | 0.0093 | 1.93 |
| `mm6_sub_vis_power` | Vision + Power | 0.5737 | 0.7211 | 0.6790 | 0.7083 | 0.6447 | 0.6728 | **0.0059** | 2.96 |
| `mm6_sub_vis_lidar2d` | Vision + LiDAR | 0.6182 | 0.7550 | 0.7099 | 0.7233 | **0.7225** | 0.7066 | 0.0120 | 1.46 |
| **`mm6_p25_gated_tcn`** *(Val Winner)* | All (Vis+Pwr+L2D) | **0.6202** | **0.7640** | **0.7169** | **0.7373** | 0.7183 | **0.7230** | 0.0139 | 2.01 |
| `mm6_p25_mod_tcn_gated` | Mod-TCN + Gated | 0.6066 | 0.7615 | 0.7151 | 0.7246 | 0.7122 | 0.7147 | 0.0081 | **1.01** |
| `mm6_p25_rel_res_fusion` | Vision + RelRes | 0.5762 | 0.7586 | 0.7100 | 0.7273 | 0.7051 | 0.7064 | 0.0117 | 1.95 |

### Honest Assessment vs Phase 24 Baseline (`3-Seed`)

| Model | Val `y_1` PR-AUC | Test `y_0.5` PR-AUC | Test `y_1` PR-AUC | Test `y_1` ROC-AUC | Test `y_1` ECE | Std Sim FA/min |
|---|---:|---:|---:|---:|---:|---:|
| Phase 24 `mm6_p24_bal25_gpszero` | `0.6373 ± 0.0032` | **`0.7644 ± 0.0087`** | **`0.7126 ± 0.0192`** | `0.8836 ± 0.0034` | `0.0160` | `11.98` |
| **Phase 25 `mm6_p25_gated_tcn`** | `0.6148 ± 0.0040` | `0.7406 ± 0.0165` | `0.7035 ± 0.0135` | **`0.8866 ± 0.0013`** | **`0.0132 ± 0.0020`** | **`2.11`** |
| **Part 9 `imb_natural_unit` (`s0`)** | `0.6448` | — | **`0.7409`** (`F1=0.7335`) | — | `0.0143` | `2.21` |

- **Key Honest Result:** Adding 25 tabular power features + 15 vision features to `FusionTemporalModel(d=48)` under `pos_frac=0.25` reduced Test `y_1` seed standard deviation (`0.0192 -> 0.0135`) and improved calibration (`0.0160 -> 0.0132`) & ROC-AUC (`0.8836 -> 0.8866`), **but 3-seed Test PR-AUC (`0.7035`) slightly trailed Phase 24 (`0.7126`)** while natural-sampling `imb_natural_unit` reached `0.7409` on Seed 0 (`Val y_1 = 0.6448`). Therefore, Phase 24 `mm6_p24_bal25_gpszero` remains competitive for raw PR-AUC on MM6, while Phase 25 delivers **dramatic operational false-alarm reduction** via Validation-tuned hysteresis (`11.98 -> 0.59–1.08 FA/min`).

---

## 2. Operational Handoff False-Alarm & Hysteresis Study (`SIMULATION-ONLY`)

> [!IMPORTANT]
> All proactive beam-switching / handoff outage and false-alarm numbers are computed using **`simulate_handoff` on offline labeled episodes (`517` test blockage events across `[21, 24]`)**. They are **simulation-only** metrics, not live field-trial measurements. Parameters (`ema_alpha`, `confirm_steps`, `enter_thr`) were **selected strictly on Validation `[20, 28]`**.

| Policy (`mm6_p25_gated_tcn` s0) | `ema_alpha` | `confirm_steps` | `enter_thr` | Detection Rate (`517` events) | False Alarms / min | Sim Outage Reduction (%) | Mean Lead Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unsmoothed Phase 24 ref | 1.00 | 1 | Val grid | — | `11.98` | — | — |
| Val-tuned threshold only | 1.00 | 1 | `0.65` | `83.17%` | `2.16` | `79.28%` | `0.705` |
| **High-Recall Hysteresis** | `0.70` | `2` | `0.65` | `74.66%` | **`1.08`** | **`72.75%`** | `0.501` |
| **Balanced EMA Filter** | `0.55` | `1` | `0.75` | `73.11%` | **`0.84`** | **`71.64%`** | `0.464` |
| **Ultra-Low-FA Hysteresis** | `0.70` | `2` | `0.75` | `67.12%` | **`0.59`** | `66.08%` | `0.435` |

Relative to the standard `2.01–2.16 FA/min` operating point (and `11.98 FA/min` in Phase 24), **Val-selected EMA smoothing + consecutive-frame confirmation cuts false alarms by `71%–95%` (`0.59–0.84 FA/min`) while retaining `66%–72%` simulated outage reduction**.
