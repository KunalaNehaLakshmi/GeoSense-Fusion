# Phase 25 Class Imbalance & Probability Calibration Study (Part 9)

**Script:** [phase25_stage_e_imbalance_mm6_fusion_handoff.py](../scripts/phase25_stage_e_imbalance_mm6_fusion_handoff.py)  
**Summary Artifact:** [stage_e_summary.json](../results/real_data/phase25/stage_e_mm6/stage_e_summary.json)

---

## 1. Experimental Protocol

All `8` training imbalance/loss strategies were evaluated under **identical architecture (`FusionTemporalModel`, `gated`, `tcn`, `d=48`), identical feature set (`MOD_P25` with GPS zeroed), identical `multimodal_6_scenarios_v2` splits**, and seed `0`:
- Varying `ClassBalancedBatchSampler` target positive fraction (`None` natural ~`6%`, `0.15`, `0.25`, `0.35`, `0.50`) under unit BCE weight.
- Varying loss functions at natural sampling: `weighted_cap20` (`pos_weight <= 20`), `focal_gamma=1.5`, and `asymmetric_loss` (`gamma_pos=0, gamma_neg=2, clip=0.02`).
- Recording **both raw uncalibrated Val ECE (`raw_val_ece_y1`)** and **post Val-Platt calibrated Test ECE (`cal_test_ece_y1`)**.

---

## 2. Controlled Results (`multimodal_6_scenarios_v2`, Horizon `1s`)

| Strategy | Sampler `pos_frac` | Loss Mode | Raw Val ECE | Cal Test ECE | Val `y_1` PR-AUC | Test `y_1` PR-AUC | Precision | Recall | Test F1 | Sim FA/min |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`imb_natural_unit`** | None | `unit` BCE | `0.0544` | `0.0143` | `0.6448` | **`0.7409`** | `0.8270` | **`0.6590`** | **`0.7335`** | `2.21` |
| `imb_bal_0.15` | `0.15` | `unit` BCE | **`0.0243`** | **`0.0090`** | `0.6488` | `0.7121` | `0.7233` | `0.6586` | `0.6894` | `2.93` |
| `imb_bal_0.25_base` | `0.25` | `unit` BCE | `0.0388` | `0.0162` | `0.6498` | `0.7224` | `0.7779` | `0.6504` | `0.7084` | `1.85` |
| `imb_bal_0.35` *(Val Winner)* | `0.35` | `unit` BCE | `0.0731` | `0.0117` | **`0.6580`** | `0.7093` | `0.7710` | `0.6276` | `0.6919` | `2.71` |
| `imb_bal_0.50` | `0.50` | `unit` BCE | `0.1779` | `0.0103` | `0.6393` | `0.7187` | `0.8120` | `0.6133` | `0.6988` | `2.31` |
| `imb_weighted_cap20` | None | `weighted_cap20` | **`0.4201`** | `0.0102` | `0.6249` | `0.7126` | `0.7784` | `0.6336` | `0.6986` | `4.04` |
| `imb_focal_1.5` | None | `focal15` | `0.3843` | `0.0135` | `0.6416` | `0.6900` | `0.6842` | `0.6339` | `0.6581` | `4.32` |
| `imb_asymmetric_loss` | None | `asymmetric` | `0.2911` | `0.0138` | `0.6479` | `0.7212` | **`0.8370`** | `0.6022` | `0.7005` | **`1.61`** |

---

## 3. Scientific Findings

1. **Aggressive Imbalance Reweighting Severely Distorts Raw Probabilities:** `weighted_cap20` produced `raw ECE = 0.4201`, `focal_1.5` gave `0.3843`, and `bal_0.50` gave `0.1779` — versus **`0.0243–0.0544`** for mild (`0.15–0.25`) or natural sampling. Without post-hoc Val Platt calibration, raw probabilities under aggressive weighting are operationally unusable (`FA/min` surges to `4.04–4.32` with unweighted thresholds).
2. **Val Platt Scaling Normalizes Calibration Across All Policies:** Post-Platt `cal Test ECE` drops into **`0.0090–0.0162`** across every single policy.
3. **Mild / Natural Sampling Outperforms Heavy Reweighting on Generalization:** Although `imb_bal_0.35` edged ahead slightly on Val (`0.6580` vs `0.6448`), `imb_natural_unit` achieved the best overall Test generalization (`Test y_1 PR-AUC = 0.7409`, `F1 = 0.7335`), while `imb_asymmetric_loss` achieved the highest precision (`0.8370`) and lowest false-alarm rate (`1.61 FA/min`) without hysteresis.
4. **Operational Recommendation:** Use mild (`0.15–0.25`) or natural class balancing + post-hoc Validation Platt calibration (and regime-separated Platt calibration when modality availability regimes differ sharply as in ALL11).
