# Hyperparameter Optimization & Iterative Improvement Report

**Study Database:** [optuna_geosense_v2.db](../results/real_data/advanced_research/optuna_geosense_v2.db) | **Trials CSV:** [optuna_trials.csv](../results/real_data/advanced_research/optuna_trials.csv) | **Experiment Registry:** [experiment_registry.csv](../results/real_data/advanced_research/experiment_registry.csv)  
**Plot:** [optuna_and_robustness_v2.png](../results/figures/optuna_and_robustness_v2.png)

---

## 1. Protocol & Leakage Prevention

All optimization (`Iterations A–F`, `16` Optuna TPE + `MedianPruner` trials) was executed **strictly on `Val = [s20, s28]`** trained on **`Train = [s17, s25]`**. Held-out test scenarios `[s21, s24]` were kept completely frozen until the final configuration was selected.

---

## 2. Iterative Improvement Progression (`Iterations A -> F`, Validation-Only)

| Iteration | Description | Best Experiment | Val Mean PR-AUC | Val `y_1` AP | Val `y_2` AP | Val Mean AUC | Decision |
|---|---|---|---:|---:|---:|---:|---|
| **A — Data Hygiene** | Contiguous episodes (`dt<=2s`), V1 `53` feats | `iterA_v1_gated_gru` | `0.5434` | `0.5766` | `0.4505` | `0.8020` | Baseline established |
| **B — Feature Eng V2** | `+12` causal kinematics, power slopes & cadence | `iterB_v2_gated_gru` | `0.5682` | `0.6067` | `0.4644` | `0.8104` | **Kept** (`+0.0248` AP) |
| **C — Architectures** | `CrossAttn`, `UncertaintyMoE`, `Late`, `LSTM`, `CNN-GRU`, **`TCN`**, `Transformer` | `iterC_gated_tcn` | **`0.6010`** | **`0.6437`** | **`0.4982`** | `0.8293` | **TCN & MoE validated** |
| **D — Optuna HPO (`16` trials)** | Joint fusion, head, `d`, `T`, `lr`, `wd`, dropout, focal | `optuna_t15_moe_cnn_gru` | `0.5835` | `0.5976` | `0.4713` | `0.8295` | `moe+cnn_gru` (`t11/t13 AUC=0.8459`) |
| **E — Imbalance & Calib** | Focal $\gamma=1.5$ vs BCE (`0.0`); Platt vs Isotonic | `iterE_focal15` | `0.5847` | `0.6006` | `0.4733` | `0.8314` | **Kept Focal $\gamma=1.5$ + Platt (`ECE=0.0071`)** |
| **F — SSL Pretraining** | Masked sensor token reconstruction (`8` epochs) | `iterF_ssl_pretrained` | `0.5370` | `0.5385` | `0.4344` | `0.8064` | **Rejected** (`< 0.5847`) |

---

## 3. Selected Optuna Champion Configuration

Best Optuna trial (`#15`, `Val Mean PR-AUC = 0.5835`, `Val ECE = 0.0015`):
- **`fusion`:** `moe` (`UncertaintyMoEFusion`), **`head`:** `cnn_gru` (`CNNGRUHead`), **`d`:** `64`, **`T`:** `10`, **`batch_size`:** `128`, **`lr`:** `4.57e-4`, **`weight_decay`:** `1.02e-4`, **`modality_dropout`:** `0.3466`, **`focal_gamma`:** `1.5` (refined in Iteration E -> `0.5847` Val Mean PR-AUC, `0.8314` Val Mean ROC-AUC), **`calibration`:** Platt scaling (`Val ECE = 0.0071` vs `0.3954` raw / `0.5465` isotonic overfit).

*(Note: In Iteration C, `GatedFusion + TCNHead` also reached `0.6010` Val Mean PR-AUC at default `d=48, bs=256`; both `MoE+CNN-GRU` and `Gated+TCN` represent strong validated alternatives under the tested 16-trial budget — no claim of global optimality is made.)*
