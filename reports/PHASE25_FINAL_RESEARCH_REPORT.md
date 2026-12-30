# GeoSense-Fusion Phase 25 Final Research Report: Model Optimization, Generalization & Performance Engineering

**Date:** 2026-11-30  
**Scope:** Real DeepSense6G multimodal mmWave blockage prediction (ALL11 scenarios, MM6 scenarios, 2D LiDAR BEV cache)  
**Test Suite:** `.venv\Scripts\python.exe -m pytest -q` -> **`89 passed, 0 failed`**  
**Artifact Governance:** All `23` Phase 22 & Phase 24 baseline checkpoints verified byte-for-byte unchanged (`immutable_baseline_registry.json`); all `58` Phase 25 ablation runs and `81` registry checkpoints logged in [PHASE25_ABLATION_RESULTS.csv](PHASE25_ABLATION_RESULTS.csv) and [PHASE25_EXPERIMENT_REGISTRY.csv](PHASE25_EXPERIMENT_REGISTRY.csv).

---

## Executive Summary

Phase 25 systematically diagnosed the root causes limiting Phase 24 performance and executed validation-gated model optimization, causal feature engineering, calibration engineering, and robustness audits across all tracks:

1. **Solved the ALL11 Val-vs-Test Discrepancy & Branch Collapse ([PHASE25_ROOT_CAUSE_UPDATE.md](PHASE25_ROOT_CAUSE_UPDATE.md), [PHASE25_ALL11_GENERALIZATION.md](PHASE25_ALL11_GENERALIZATION.md)):**
   - **Diagnosis:** Phase 24's ALL11 gap (`Val = 0.2613` vs `Test = 0.5214`) stemmed from `49.8%` Val vs `87.5%` Test LiDAR coverage asymmetry, LiDAR gradient dominance collapsing the `lid_ok=0` pathway (`s20 = 0.1703`, `s21 = 0.2056`, forced-drop `s24 = 0.1834`), and cross-regime Platt interference (`s21 ECE: 0.0152 -> 0.0464`).
   - **Remedy (`all11_spatial_p64_lidar_res`):** Spatial 64-beam Power CNN primary anchor + additive gated 2D LiDAR residual (`20%` LiDAR dropout) + Validation-only Regime-Aware Platt calibration (`lid_ok=0` vs `lid_ok=1`).
   - **Verified Outcome (3 seeds):** Validation `1s` PR-AUC jumped **`0.2613 -> 0.4253 ± 0.0167`** (`+0.1640`); held-out Test `1s` PR-AUC jumped **`0.5214 -> 0.5804 ± 0.0304`** (beating both Phase 24 `0.5214` and Phase 22 `0.5587`), Test `0.5s` PR-AUC reached **`0.6860`**, and weakest scenario **`s21` jumped `+52%` relative (`0.1966 -> 0.2995`)**. Under total LiDAR outage (`drop_lidar_forced`), Test holds **`0.3354`** smoothly across all scenarios.

2. **Stronger Power-Only 64-Beam Physics Representation ([PHASE25_POWER_ONLY_IMPROVEMENT.md](PHASE25_POWER_ONLY_IMPROVEMENT.md)):**
   - Adding causal 5-channel 64-beam spatial-temporal tensors and `25` causal physics features (`POWER64_P25_COLS`) in **`p25_feat_hybrid_tcn`** raised 3-seed ALL11 Test `1s` PR-AUC from `0.3109 ± 0.0063` to **`0.3508 ± 0.0129`** (`+0.0399`, **`7.7x`** the early `0.0457` baseline), Test `0.5s` PR-AUC to **`0.5639 ± 0.0152`** (`+0.0519`), and lowered Test ECE from `0.0113` to **`0.0071`**.

3. **Multi-Scale Camera Onset Precision & Trajectory Proof ([PHASE25_CAMERA_ONLY_IMPROVEMENT.md](PHASE25_CAMERA_ONLY_IMPROVEMENT.md)):**
   - Adding 15 causal geometric/TTC/flow-divergence dynamics (`VISION_P25_ALL_EXTRA_COLS`) and multi-scale attention (**`cam_p25_ms_attn`**) boosted 3-seed `0.5s` onset PR-AUC by **`+0.0960` (`0.6529 -> 0.7489 ± 0.0254`)**, `1s` PR-AUC to **`0.6977 ± 0.0064`** (`+0.0057`), and Test F1 to `0.7159 ± 0.0022`.
   - On frames where vehicles are already present (`n = 9,412`), `cam_p25_ms_attn` achieves **`0.9006`** `1s` PR-AUC vs raw detection density (`0.2925`) and center occupancy (`0.2468`), proving genuine trajectory-timing prediction. On `s21`, DeepSORT (`conf=0.25`, AP=`0.3239`) outperformed ByteTrack (`conf=0.15`, AP=`0.2571`).

4. **2D LiDAR Corridor BEV Stabilization & Sparse-Cell Robustness ([PHASE25_2D_LIDAR_IMPROVEMENT.md](PHASE25_2D_LIDAR_IMPROVEMENT.md)):**
   - **`p25_corridor_bev_gru`** (explicit range/azimuth positional encoding + corridor pooling + spatial dropout) raised 3-seed Test `1s` PR-AUC from `0.6757 ± 0.0705` (Phase 22 re-run under identical deterministic seeds) to **`0.7527 ± 0.0189`** (`3.7x` lower variance), raised `0.5s` PR-AUC to **`0.7382`** (`+0.0741`), improved `s24` (`0.6944 -> 0.7562`), and outperformed the preserved Phase 22 `lidar2d_bev_cnn_gru_s0` checkpoint under 20% cell drop (`0.6515 vs 0.6224`), 40% cell drop (`0.4605 vs 0.4222`), and sensor noise (`0.5968 vs 0.5299`).

5. **Class Imbalance Clarity & Simulation-Only Operational Handoff Gains ([PHASE25_CLASS_IMBALANCE_STUDY.md](PHASE25_CLASS_IMBALANCE_STUDY.md), [PHASE25_MULTIMODAL_IMPROVEMENT.md](PHASE25_MULTIMODAL_IMPROVEMENT.md)):**
   - Controlled 8-policy comparison proved aggressive oversampling (`pos_frac=0.50`: `raw ECE = 0.1779`) and heavy positive weights (`weighted_cap20`: `raw ECE = 0.4201`) distort raw calibration, whereas natural/mild balancing + Val Platt scaling maintains `cal ECE = 0.009–0.016` and reaches `0.7409` Seed-0 PR-AUC under `imb_natural_unit`.
   - On MM6 multi-seed (`pos_frac=0.25`), `mm6_p25_gated_tcn` (`0.7035 ± 0.0135`) showed lower seed variance and better calibration (`ECE = 0.0132 vs 0.0160`) but did not exceed Phase 24's raw PR-AUC (`0.7126 ± 0.0192`). **Operationally**, Validation-tuned hysteresis (`ema_alpha=0.70, confirm_steps=2, enter_thr=0.75`) cut **simulation-only** false alarms from Phase 24's `11.98 FA/min` (and `2.01 FA/min` standard threshold) down to **`0.59–1.08 FA/min`** (`66.08%–72.75%` outage reduction across `517` test blockage events).

---

## Sub-Report Index & Reproducibility

- Root-Cause & Leakage Audit: [PHASE25_ROOT_CAUSE_UPDATE.md](PHASE25_ROOT_CAUSE_UPDATE.md)
- Power-Only 64-Beam Track: [PHASE25_POWER_ONLY_IMPROVEMENT.md](PHASE25_POWER_ONLY_IMPROVEMENT.md)
- Camera-Only Track: [PHASE25_CAMERA_ONLY_IMPROVEMENT.md](PHASE25_CAMERA_ONLY_IMPROVEMENT.md)
- 2D LiDAR BEV Track: [PHASE25_2D_LIDAR_IMPROVEMENT.md](PHASE25_2D_LIDAR_IMPROVEMENT.md)
- Class Imbalance & Calibration Study: [PHASE25_CLASS_IMBALANCE_STUDY.md](PHASE25_CLASS_IMBALANCE_STUDY.md)
- Multimodal Fusion & Simulation-Only Handoff Study: [PHASE25_MULTIMODAL_IMPROVEMENT.md](PHASE25_MULTIMODAL_IMPROVEMENT.md)
- ALL11 Generalization & 6-Subset Study: [PHASE25_ALL11_GENERALIZATION.md](PHASE25_ALL11_GENERALIZATION.md)
- Robustness, Noise & Block-Bootstrap CIs: [PHASE25_ROBUSTNESS_REPORT.md](PHASE25_ROBUSTNESS_REPORT.md)
- Side-by-Side 3-Seed Model Comparison: [PHASE25_MODEL_COMPARISON.md](PHASE25_MODEL_COMPARISON.md)
- Complete Checkpoint & SHA256 Registry: [PHASE25_EXPERIMENT_REGISTRY.csv](PHASE25_EXPERIMENT_REGISTRY.csv)
- Complete Ablation Table: [PHASE25_ABLATION_RESULTS.csv](PHASE25_ABLATION_RESULTS.csv)
