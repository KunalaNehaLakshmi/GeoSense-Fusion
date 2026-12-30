# Robustness & Generalization Stress-Test Report

**Output Data:** [advanced_research_summary.json](../results/real_data/advanced_research/advanced_research_summary.json) | **Plot:** [optuna_and_robustness_v2.png](../results/figures/optuna_and_robustness_v2.png)

---

## 1. Stress-Test Results on Frozen Unseen Scenarios (`Test = s21 + s24`)

Evaluated `champion_s0` (`UncertaintyMoEFusion + CNN-GRU + V2 + Focal 1.5 + Platt`, `N = 58,454` windows @ `1.0 s`):

| Condition | `0.5 s` PR-AUC | `1.0 s` PR-AUC (`ROC-AUC`) | `1.0 s` F1 | `1.0 s` ECE | `2.0 s` PR-AUC | Mean PR-AUC |
|---|---:|---|---:|---:|---:|---:|
| **Clean (All Available Modalities)** | **`0.7763`** | **`0.7182` (`0.8994`)** | `0.6942` | `0.0062` | **`0.5539`** | **`0.6828`** |
| **Drop GPS** | `0.7759` | `0.7180` (`0.9000`) | `0.6920` | `0.0062` | `0.5536` | `0.6825` |
| **Drop mmWave Power** | `0.7665` | `0.7145` (`0.8981`) | **`0.6965`** | **`0.0037`** | `0.5473` | `0.6761` |
| **Drop 2D LiDAR** | `0.7548` | `0.6832` (`0.8547`) | `0.6860` | `0.0065` | `0.5235` | `0.6539` |
| **Drop Vision** | `0.3489` | `0.2910` (`0.6633`) | `0.2750` | `0.0084` | `0.2515` | `0.2971` |
| **Drop Vision + 2D LiDAR** | `0.1683` | `0.1393` (`0.6254`) | `0.0219` | `0.0248` | `0.1893` | `0.1656` |
| **Gaussian Sensor Noise ($\sigma = 0.5$)** | `0.7007` | `0.5990` (`0.8593`) | `0.5316` | `0.0370` | `0.4499` | `0.5832` |
| **Gaussian Sensor Noise ($\sigma = 1.0$)** | `0.4942` | `0.4174` (`0.8034`) | `0.3682` | `0.0587` | `0.3202` | `0.4106` |

---

## 2. Multi-Seed Stability & 95% Bootstrap Confidence Intervals (`Test = s21 + s24`)

Across `3` independent random seeds (`0, 1, 2`):
- **`0.5 s`:** `PR-AUC = 0.7512 ± 0.0288`, `ROC-AUC = 0.9453 ± 0.0046`, `F1 = 0.7029 ± 0.0275`
- **`1.0 s`:** **`PR-AUC = 0.7105 ± 0.0082` (`95% CI: [0.7005, 0.7318]`)**, **`ROC-AUC = 0.8990 ± 0.0036` (`95% CI: [0.8920, 0.9064]`)**, `F1 = 0.6823 ± 0.0165`
- **`2.0 s`:** `PR-AUC = 0.5363 ± 0.0160`, `ROC-AUC = 0.7504 ± 0.0161`, `F1 = 0.5070 ± 0.0420`

### Per-Scenario Generalization (Champion Seed 0)
- **Scenario 21 (`RGB + Power + GPS`, no LiDAR, `5.88 Hz`):** `y_0.5 AP = 0.6617`, `y_1 AP = 0.6983` (`AUC = 0.8754`), `y_2 AP = 0.5910`
- **Scenario 24 (`RGB + Power + GPS + 2D LiDAR`, `9.01 Hz`):** `y_0.5 AP = 0.8952` (`AUC = 0.9882`), `y_1 AP = 0.7534` (`AUC = 0.9193`), `y_2 AP = 0.5249`

**Key Generalization Insight:** `UncertaintyMoEFusion` trained with `0.347` modality dropout maintains `0.2910` PR-AUC (`0.6633` ROC-AUC) when Vision fails completely—more than **double** the prior `GatedFusion` score (`0.1203`) under camera failure—and degrades smoothly under $\sigma=0.5$ z-score sensor noise (`0.5990` `y_1` AP, `0.8593` AUC).
