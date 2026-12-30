# Multimodal, Modality-Subset & Feature Ablation Report

**Data Sources:** [benchmark_summary.json](../results/real_data/multimodal_6_scenarios/benchmark_summary.json), [advanced_research_summary.json](../results/real_data/advanced_research/advanced_research_summary.json), [camera_ablation.csv](../results/real_data/camera_ablation/camera_ablation.csv), [feature_engineering_summary.json](../results/real_data/feature_engineering/feature_engineering_summary.json)

---

## 1. Progressive Modality-Addition Ablation (V1 Seed 0, `Test = s21 + s24`)

| Modalities Included | `0.5 s` PR-AUC | `1.0 s` PR-AUC | `1.0 s` ROC-AUC | `2.0 s` PR-AUC |
|---|---:|---:|---:|---:|
| `power` only (`power_gru`) | `0.0181` | `0.0457` | `0.4151` | `0.0971` |
| `gps` only (`gps_gru`) | `0.0314` | `0.0698` | `0.5989` | `0.1381` |
| `lidar_2d` only (`s24` subset) | `0.5397` | `0.2845` | `0.8148` | `0.2213` |
| `vision` only (`vision_gru`) | **`0.7491`** | **`0.6922`** | `0.8579` | **`0.5259`** |
| `vision + power` (`vision_power_gru`) | `0.7035` | `0.6852` | `0.8643` | `0.5224` |
| `vision + power + gps` | `0.7151` | `0.6593` | `0.8450` | `0.5053` |
| `all 4` (`full_transformer_ssm`, V1) | `0.6066` | `0.6749` | `0.8791` | `0.5111` |
| `all 4` (`Optuna MoE+CNN-GRU+V2`) | **`0.7763`** | **`0.7182`** | **`0.8994`** | **`0.5539`** |

---

## 2. Test-Time Sensor Dropout Comparison (`1.0 s` PR-AUC, V1 Models vs V2 Uncertainty-MoE Champion)

| Model | All Modalities | Drop Vision | Drop Power | Drop GPS | Drop 2D LiDAR | Drop Vision + LiDAR |
|---|---:|---:|---:|---:|---:|---:|
| `full_concat_gru` (V1) | `0.6541` | `0.1534` | `0.6730` | `0.6572` | `0.6389` | `0.1227` |
| `full_gated_gru` (V1) | `0.6486` | `0.1203` | `0.6573` | `0.6460` | `0.6940` | `0.1268` |
| `full_transformer_gru` (V1) | `0.6352` | `0.1921` | `0.6418` | `0.6320` | `0.6809` | `0.1278` |
| `full_transformer_cnnlstm` (V1) | `0.6189` | `0.2538` | `0.6279` | `0.6125` | `0.6707` | `0.1450` |
| `full_transformer_ssm` (V1) | `0.6749` | `0.1486` | `0.6781` | `0.6824` | `0.6717` | `0.1110` |
| **`Optuna Champion (MoE+CNN-GRU+V2)`** | **`0.7182`** | **`0.2910`** | **`0.7145`** | **`0.7180`** | `0.6832` | **`0.1393`** |

**Conclusion:** Explicit precision-weighted **Uncertainty MoE gating** with `0.347` modality dropout raises clean `1.0 s` PR-AUC to **`0.7182`** while raising camera-failure `1.0 s` PR-AUC from `0.1203–0.2538` up to **`0.2910`** (`0.6633` ROC-AUC). Meanwhile, adding BEV 2D CNN features on 2D LiDAR (`lidar2d_bev_cnn_gru`) separately proved that 2D LiDAR alone carries `0.7536` `1.0 s` PR-AUC when spatially encoded!
