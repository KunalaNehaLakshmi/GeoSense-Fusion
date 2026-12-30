# Master Model Comparison Report (Real DeepSense 6G)

**Benchmark Data:** [benchmark_summary.json (V1)](../results/real_data/multimodal_6_scenarios/benchmark_summary.json), [all_11_scenarios_sensor](../results/real_data/all_11_scenarios_sensor/benchmark_summary.json), [advanced_research_summary.json](../results/real_data/advanced_research/advanced_research_summary.json), [lidar2d_benchmark.json](../results/real_data/lidar2d/lidar2d_benchmark.json), [radar_lidar3d_results.json](../results/real_data/radar_lidar3d/radar_lidar3d_results.json)

---

## 1. Frozen Unseen-Scenario Blockage Prediction (`multimodal_6_scenarios`, `Test = s21 + s24`)

### A. V1 Baselines & Multi-Seed Multimodal Models (`53` Features, Seed 0 or 3-Seed Mean ± Std)

| Model Family | Params | `0.5 s` PR-AUC | `1.0 s` PR-AUC | `1.0 s` ROC-AUC | `1.0 s` F1 | `2.0 s` PR-AUC |
|---|---:|---|---|---|---|---|
| `baseline_majority_class` | — | `0.0244` | `0.0540` | `0.5000` | `0.0000` | `0.1069` |
| `baseline_persistence_powdrop` | — | `0.1172` | `0.0998` | `0.4701` | `0.0985` | `0.1328` |
| `baseline_logistic_multimodal` | — | `0.5793` | `0.6150` | `0.8810` | `0.6282` | `0.4497` |
| `baseline_histgb_vision` | — | `0.7498` | `0.6937` | `0.8632` | `0.7015` | `0.5016` |
| `baseline_histgb_multimodal` | — | `0.7380` | `0.6746` | `0.8523` | `0.5964` | `0.4843` |
| `power_gru` (V1) | `25,395` | `0.0181` | `0.0457` | `0.4151` | `0.1024` | `0.0971` |
| `gps_gru` (V1) | `25,011` | `0.0314` | `0.0698` | `0.5989` | `0.1024` | `0.1381` |
| `vision_gru` (V1) | `25,779` | `0.7491` | `0.6922` | `0.8579` | `0.7120` | `0.5259` |
| `full_concat_gru` (`3` seeds) | `34,755` | `0.6936 ± 0.0435` | `0.6593 ± 0.0125` | `0.8936 ± 0.0091` | `0.6725 ± 0.0146` | `0.4952 ± 0.0248` |
| `full_gated_gru` (`3` seeds) | `27,700` | `0.7320 ± 0.0087` | `0.6825 ± 0.0242` | `0.8851 ± 0.0095` | **`0.6981 ± 0.0210`** | `0.5004 ± 0.0250` |
| `full_transformer_gru` (`3` seeds) | `63,459` | `0.6987 ± 0.0266` | `0.6786 ± 0.0307` | `0.8837 ± 0.0034` | `0.6500 ± 0.0898` | `0.5094 ± 0.0259` |
| `full_transformer_cnnlstm` (`3` seeds) | `84,131` | `0.6916 ± 0.0139` | `0.6675 ± 0.0358` | `0.8866 ± 0.0066` | `0.6260 ± 0.0665` | `0.4961 ± 0.0230` |
| `full_transformer_ssm` (`3` seeds) | `78,003` | `0.6612 ± 0.0485` | `0.6798 ± 0.0082` | `0.8901 ± 0.0092` | `0.6394 ± 0.0517` | `0.5140 ± 0.0070` |
| **`Optuna Champion (MoE + CNN-GRU + V2 + Focal 1.5)` (`3` seeds)** | `91,045` | **`0.7512 ± 0.0288`** | **`0.7105 ± 0.0082`** | **`0.8990 ± 0.0036`** | `0.6823 ± 0.0165` | **`0.5363 ± 0.0160`** |

- The Optuna-tuned `UncertaintyMoEFusion + CNN-GRU` (`V2` features + `Focal 1.5` + Platt scaling) improves unseen test PR-AUC over the best prior V1 architecture (`full_gated_gru`) at **every single horizon**: **`+0.0192` @ 0.5 s**, **`+0.0280` @ 1.0 s** (`3×` lower seed-to-seed std: `0.0082` vs `0.0242`), and **`+0.0359` @ 2.0 s** (`0.5004 -> 0.5363`), while achieving `0.0062` ECE and `81.14%` proactive outage reduction.

---

## 2. Validation Comparison Across All Fusion & Temporal Families (`Iteration C`, `Val = s20 + s28`)

| Fusion + Head | Params | Latency (ms/sample) | Val `0.5 s` AP | Val `1.0 s` AP | Val `2.0 s` AP | Val Mean AP | Val Mean AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `concat + gru` | `37,827` | `1.602` | `0.6185` | `0.5482` | `0.4245` | `0.5304` | `0.7961` |
| `late + gru` | `37,784` | `2.081` | `0.5983` | `0.5462` | `0.4238` | `0.5228` | `0.7886` |
| `cross_attn + gru` | `54,675` | `3.187` | `0.5744` | `0.5648` | `0.4259` | `0.5217` | `0.7943` |
| `moe + gru` | `53,405` | `3.130` | `0.6038` | `0.5803` | `0.4643` | `0.5495` | `0.8216` |
| `gated + lstm` | `35,716` | `1.846` | `0.6455` | `0.6023` | `0.4561` | `0.5680` | `0.8073` |
| `gated + cnn_gru` | `40,772` | `2.482` | `0.6378` | `0.5970` | `0.4685` | `0.5678` | `0.8104` |
| `transformer + gru` | `64,227` | `2.886` | `0.6418` | `0.6109` | `0.4814` | `0.5781` | `0.8206` |
| `transformer + tf_enc` | `83,379` | `5.976` | `0.5933` | `0.6233` | `0.4862` | `0.5676` | `0.8262` |
| `cross_attn + ssm` | `69,219` | `8.973` | `0.6610` | `0.6194` | `0.4624` | `0.5809` | `0.8023` |
| `moe + tcn` | `109,533` | `4.321` | `0.6191` | `0.6334` | `0.4918` | `0.5814` | **`0.8294`** |
| **`gated + tcn`** | `84,548` | `3.100` | **`0.6611`** | **`0.6437`** | **`0.4982`** | **`0.6010`** | `0.8293` |

---

## 3. Domain-Specific Sensor Benchmarks Summary

- **2D LiDAR-Only Blockage (`Test = s24 + s27`):** **`lidar2d_bev_cnn_gru` (`0.8034` @ 0.5 s, `0.7536` @ 1.0 s, `0.9044` AUC)** nearly doubles handcrafted 2D LiDAR (`0.4065` @ 1.0 s).
- **11-Scenario Sensor Bundle (`Test = s21 + s24 + s27`, vision missing on `s27`):** `all11_sensor_concat_gru` hits `0.5900` AP @ 0.5 s overall (`0.7632` AP @ 0.5 s on `s27` from `2D LiDAR + power + GPS`, vs `0.2745` for `all11_power_gru`).
- **3D LiDAR & Radar Auxiliary Tasks (`s31–34`, episode-grouped):** `lidar3d_voxel_beam8` reaches **`48.76%` Top-1 / `65.42%` Top-2** 8-sector beam accuracy; `radar_cnn_gru_beam8` reaches **`35.22%` Top-1 / `52.00%` Top-2** (`2.8×–3.9×` random baseline `12.5%`).
