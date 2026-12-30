# GeoSense-Fusion — Final Independent Reproducibility Audit

**Audit Date:** `2026-11-28`  
**Audited Implementation:** `GeoSense-Fusion v0.4.1` (`.`), Python `3.11.9` (`.venv`), PyTorch `2.11.0+cu128`, RTX 4050 Laptop GPU  
**Scope:** Independent, read-only forensic audit of `FINAL_RESEARCH_REPORT.md` and supporting Phase 1–21 deliverables. **No model weights, `src/` modules, scripts, or existing benchmark outputs were modified.**

---

## Executive Verdict

- **Multimodal Champion (`MoE + CNN-GRU + Causal V2 + Focal 1.5 + Platt`, 3 seeds):** The reported frozen test results (`0.5 s PR-AUC = 0.7512 ± 0.0288`, `1.0 s PR-AUC = 0.7105 ± 0.0082`, `2.0 s PR-AUC = 0.5363 ± 0.0160`, `1.0 s ROC-AUC = 0.8990 ± 0.0036`) and `drop_vision` resilience (`0.2910` PR-AUC / `0.6633` ROC-AUC) **reproduce to 4 decimal places** directly from the saved checkpoints, **with two critical provenance qualifications**: (1) `champion_s{1,2}.pt` did not serialize Platt `(a, b)` parameters to disk (only `champion_exported/model_spec.json` did for seed 0), and top-level `ckpt["model"]` stores the last early-stopped epoch rather than `ckpt["state"]["best_state"]`; (2) Optuna selected `MoE + CNN-GRU` (`0.5835` Val Mean AP, refined to `0.5847`) only over the 16 Optuna trials, whereas un-tuned `IterC gated + tcn` scored higher on validation (`0.6010`) outside the Optuna study.
- **Test Scenario Isolation:** **Verified clean across the entire benchmark and Optuna pipeline.** Scenarios `21` and `24` (plus `27` where applicable) were strictly excluded from normalization fitting, feature selection, Optuna HPO, early stopping, Platt calibration, and threshold selection. Standalone demonstration notebooks (`02, 03, 08, 09`) evaluate on `notebook_real_sample.csv` (`s21 + s24`), but those artifacts are strictly separated from all research benchmark splits.
- **2D LiDAR BEV Benchmark (`0.8034 / 0.7536 / 0.9044`):** **`Implemented but not independently reproduced` (Exact Numbers).** `scripts/run_lidar2d_benchmark.py` saved **no checkpoints and no raw predictions** (`only lidar2d_benchmark.json`), initialized model weights **before** calling `torch.manual_seed(42)`, used non-deterministic CUDA fp16 ops, lacked Platt scaling (`ECE = 0.34`), and ranked `lidar2d_bev_cnn_gru` over `lidar2d_polar_cnn_gru` despite lower `Val Mean AP` (`0.4959` vs `0.5077`). A deterministic re-run confirms strong 2D LiDAR-only generalization on both held-out intersections (`s24 y_1 PR-AUC = 0.6882`, `s27 y_1 PR-AUC = 0.7331`, combined `0.6756`, event detection `91.10%` at `2.80 FA/min`), while failing to bit-reproduce the headline `0.8034 / 0.7536 / 0.9044` run.
- **Handoff Simulation (`81.14%`), Geometry/SLAM (`0.7359 m`), and Radar/3D-LiDAR (`48.76%` / `35.22%`):** Handoff `81.14%` matches bit-for-bit (`Simulation-only result`, lead-time distribution `min=0.111 s, median=0.750 s, p90=1.200 s`); Geometry intrinsic/extrinsic/SfM/`VO ATE` metrics are all **synthetic unit fixtures** except uncalibrated `s21/s32` epipolar + static-BS GPS checks; Radar and 3D-LiDAR results are strictly **auxiliary beam/localization tasks** with zero fabricated blockage correspondence.

---

## Section 1 — Headline Claims Verification, Checkpoints & SHA256 Provenance

> **Global Raw Prediction Artifact Finding:** Across the entire `results/` tree, **zero pipelines saved raw per-sample prediction arrays (`.npy`, `.npz`, `.parquet`, or sample-level `.csv` predictions)** — only trained `.pt` weights and aggregated metric JSONs exist. Every recomputed metric in this audit was regenerated directly from saved `.pt` weights via read-only inference on disk-resident split manifests (or by deterministic re-training where checkpoints were absent).

| Claim ID | Metric & Reported Value | Architecture & Config | Dataset & Split Manifest (`Train` / `Val` / `Test`) | Script / Command | Saved Artifact & Exact SHA256 | Recomputed Result & Audit Status |
|---|---|---|---|---|---|---|
| **C01–C03** | `0.5s PR-AUC 0.7512±0.0288`; `1.0s PR-AUC 0.7105±0.0082` (`CI95 [0.7005, 0.7318]`), `ROC 0.8990±0.0036` (`CI [0.8920, 0.9064]`); `2.0s PR-AUC 0.5363±0.0160`, `ROC 0.7504±0.0161` | `FusionTemporalModel(moe, cnn_gru, d=64, T=10, focal=1.5, drop=0.3466, lr=4.57e-4, bs=128)` (`91,045` params), `seeds=(0,1,2)`, `300`-sample bootstrap CI (`seed=42`) | `multimodal_6_scenarios_v2`: `Tr=[17,25]` (`148,549` rows), `Va=[20,28]` (`128,078` rows), `Te=[21,24]` (`60,000` rows, `N_w=58,464 / 58,454 / 58,431`) | `scripts/run_advanced_fusion_and_optuna.py` -> `results/real_data/advanced_research/advanced_research_summary.json` | `champion_exported/model_state.pt`: `2c71fb005fdfcf0c480dc00201fd6675622c03a78781941de7c248158c366bdb`<br>`champion_exported/model_spec.json`: `01b85dab3b66a64f4d3bcd72dd5a247de0fa7396b76f15b9de4ebf2052574c92`<br>`champion_s0.pt`: `ceb61fbf9fc9107613a07056235090bee3b66c179cacf9133c104a667bf22c50`<br>`champion_s1.pt`: `99094483e576886d857e07a90a915f8057517d236d4a163fe1ea105f28b1c988`<br>`champion_s2.pt`: `fba0bd3b332a67aeab4f061d7467af4f8cf33ce5556c303dda5704136da20a4f` | Exact 4-decimal match across all 3 seeds from `state["best_state"]` + Val-only Platt (`0.7512±0.0288`, `0.7105±0.0082`, `0.5363±0.0160`, `0.8990±0.0036`) — **`Reproduced with qualification`** |
| **C04** | Seed-0 `drop_vision`: `1.0s PR-AUC 0.2910`, `ROC 0.6633` (vs `0.1203` Gated) | Same Seed-0 `champion_exported` + `drop_modalities(["vision"])` | Same `multimodal_6_scenarios_v2` `test_episodes.pkl` (`N=58,454`, `pos=3,155`) | `scripts/run_advanced_fusion_and_optuna.py` -> `advanced_research_summary.json` | `champion_exported/model_state.pt` (`2c71fb00...`) | Exact match: `0.2910` (`0.290969`) PR-AUC, `0.6633` (`0.663346`) ROC-AUC, `0.2750` F1 — **`Independently reproduced`** |
| **C05** | Prior V1 `full_gated_gru` 3-seed: `0.5s 0.7320±0.0087`; `1.0s 0.6825±0.0242` (`ROC 0.8851±0.0095`); `2.0s 0.5004±0.0250` | `FusionTemporalModel(gated, gru, d=48, T=10)`, V1 `53` feats (`27,700` params), `seeds=(0,1,2)` | `multimodal_6_scenarios`: `Tr=[17,25]`, `Va=[20,28]`, `Te=[21,24]` | `scripts/run_real_benchmark.py --bundle multimodal_6_scenarios` -> `benchmark_summary.json` | `full_gated_gru_s0/best_model.pt`: `e1a4b63ea89625dc8613b57fb29d5b7ffb8d6caebeed04d6fc1918a66a8bdcf7`<br>`full_gated_gru_s0/final_model.pt`: `5959b631a4742a0424daf8356dc6fb52594eb663fb0119962ecaacb8b4e39378` (`cal=True`)<br>`s1/best_model.pt`: `e938c4a09cdcf81385081de33b50fb64f70c0d33cdf2929d46293a2d427d8e01`<br>`s2/best_model.pt`: `94d4900a0c46f7041a1fbcd075b483010a0e513c5a11646b14a6cfad7cd8b700` | Verified exact per-seed `metrics.json` match (`0.6486`, `0.6954`, `0.7036` -> `0.6825±0.0242`) — **`Independently reproduced`** |
| **C06** | `all11_sensor_concat_gru`: `0.5s 0.5900` overall; `0.7632` on `s27` vs `0.2745` (`all11_power_gru`) | `concat+gru` (`power+gps+lidar_2d`, `31,203` params) vs `power_gru` (`25,395` params), `seed=0` | `all_11_scenarios_sensor`: `Tr=[17,18,19,25,26,29]` (`608,549` rows), `Va=[20,28]`, `Te=[21,24,27]` (`160,000` rows) | `scripts/run_real_benchmark.py --bundle all_11_scenarios_sensor` -> `benchmark_summary.json` | `all11_sensor_concat_gru_s0/best_model.pt`: `1c59b668a88b8019443b497bec354dead97f585b8478ce55ae4e63906f858aea`<br>`all11_sensor_concat_gru_s0/final_model.pt`: `3acedb22c4115c111676fe0381626a3072fa30cfae1a24b60f7d6665d371831c`<br>`all11_power_gru_s0/best_model.pt`: `a097eea4edc777e76c04b57e40b017c02b0950dc2b2e0c356f0463890ce70caa` | Verified `s27 y_0.5`: `0.7632` (`pos=2,297/97,004`) vs `0.2745`; overall `0.5900` — **`Independently reproduced`** |
| **C07** | 2D LiDAR `lidar2d_bev_cnn_gru`: `0.5s PR-AUC 0.8034 (ROC 0.9711)`, `1.0s PR-AUC 0.7536 (ROC 0.9044)` | `SensorTemporalPredictor(BEVRangeCNN2DLidar(2,64), 64, 3, "gru")`, `(2,32,32)` BEV, `63,739` params | `lidar2d_cache` (`max_rows=15,000`/scenario): `Tr=[25,26,29]`, `Va=[28]`, `Te=[24,27]` (`N_w=29,391`) | `scripts/run_lidar2d_benchmark.py` -> `results/real_data/lidar2d/lidar2d_benchmark.json` | **None saved** (neither `.pt` weights nor predictions saved to disk) | Deterministic re-run yielded `0.5s 0.6493 (ROC 0.9364)`, `1.0s 0.6756 (ROC 0.8671)` — **`Implemented but not independently reproduced`** |
| **C08** | Handoff `champion_cost_tuned` (`val_thr=0.65`): **`81.14%`** outage reduction (`14.610 s` vs `77.472 s`), `442/517`, `0` late, `2.42 FA/min` | Discrete-time `HandoffConfig(switch_delay=0.05s, reactive_detect=0.10s, fa_penalty=0.01s, cooldown=0.5s, validity=1.5s)` | `multimodal_6_scenarios_v2` `Test=[21,24]` (`3` contiguous episodes, `138.77 min`, `517` events) | `scripts/run_advanced_fusion_and_optuna.py` -> `advanced_research_summary.json` | Evaluated via `champion_exported` (`2c71fb00...`) | Exact match: `81.14%` (`14.610 s` vs `77.472 s`, `2.42 FA/min`, `442/517`) & `79.94%` rel hysteresis — **`Simulation-only result`** |
| **C09** | Camera `ByteTrack` vs `DeepSORT`: `2.67 -> 8.12` frames/ID, `559 FPS`, `187.5 MB` VRAM | `YOLOv8n (imgsz=416, conf=0.25)` + `ByteTracker` vs `DeepSORTTracker` | `600` frames from `scenario20_episodes.pkl` (Val only) | `scripts/ablate_camera_perception.py` -> `camera_ablation.json` | `artifacts/yolo/yolov8n.pt` + metric JSON | Exact values confirmed in `camera_ablation.json` — **`Independently reproduced`** |
| **C10** | Feature Eng V2 `HistGB Val y_1 PR-AUC`: `0.3458 -> 0.3996 -> 0.5192`; Neural Val Mean AP `0.5434 -> 0.5682` | HistGB `Top-30` by train MI + Val permutation importance; `V2 = V1 + 12` causal features (`65` total) | `multimodal_6_scenarios` (`V1`) / `v2` (`Tr=[17,25]` -> `Va=[20,28]`) | `scripts/engineer_and_select_features.py` -> `feature_engineering_summary.json` | `experiment_registry.csv` & `feature_engineering_summary.json` | Verified strictly Train/Val metrics & causal definitions — **`Independently reproduced`** |
| **C11** | `lidar3d_voxel_beam8`: `48.76%` Top-1 / `65.42%` Top-2; `radar_cnn_gru_beam8`: `35.22%` / `52.00%`; cross-scen `10.27%` | `VoxelBEVCNNEncoder` (`82,408` params) & `Radar2DCNNEncoder` (`81,832` params) + `GRU`, `8`-sector `unit1_beam` | `s31–34` (`episode_split_diagnostics.json`: last ~20% episodes held out per scenario; cross-scen `Tr=[31,33], Va=[34], Te=[32]`) | `scripts/check_radar_lidar3d_domain.py` & `run_radar_and_lidar3d_pipeline.py` | `radar_cnn_gru_s31_33.pt`: `9808b4f2b9b7fbff422b26e6d7b9ab885f8e51071a5e5fa2dae25989c67de9f5`<br>`lidar3d_voxel_bev_gru_s31_33.pt`: `cc719f4862973fe56319fd9af76eabcb4421c950bb354d757e2ebf4c3138597d` (range regressors only; beam8 ckpts not saved) | Verified JSON outputs; strictly **auxiliary beam-sector / GPS tasks** — **`Auxiliary-task result only`** |
| **C13** | Real `s21/s32` epipolar Sampson `0.0 / 0.2746 px`; `s32 unit1` GPS std `0.0 m`, `unit2` path `1,127.56 m` | ORB matching + RANSAC Fundamental Matrix + GPS variance check | Real `s21` & `s32` JPGs + `scenario32.pkl` | `scripts/validate_calibration_and_slam.py` -> `calibration_reconstruction_slam_results.json` | Metric JSON + raw dataset | Directly measured on real DeepSense frames — **`Independently reproduced`** |
| **C14, C16** | Intrinsic `0.1826 px`, Extrinsic `0.0483 deg / 0.0047 m`, SfM `0.3959 px`, VO `ATE RMSE = 0.7359 m` | Synthetic planar grid (`640x480`), random 3D-2D correspondences, warped poster, synthetic `1200x1600` poster canvas VO | Synthetic fixtures inside `scripts/validate_calibration_and_slam.py` (`lines 24-80, 120-153`) | `scripts/validate_calibration_and_slam.py` -> `calibration_reconstruction_slam_results.json` | Source fixture + JSON | Valid numerical/algorithmic test only, **zero real DeepSense ground truth** — **`Simulation-only result`** |
| **C12, C15, C19** | Supervised Radar/3D-LiDAR blockage; Calibrated real Camera-LiDAR projection (`K, T_cam_lidar`); World-frame 3D fusion | N/A | Disjoint datasets (`s16-29` vs `s31-34`) & `0/33` calibration ZIPs | `scripts/master_audit.py` & `validate_calibration_and_slam.py` | Blocked explicitly in code & JSON (`H=None, T_lidar_camera=None`) | Confirmed **blocked by missing data** (`C12, C15`) and **not demonstrated** (`C19`) |

---

## Section 2 — Test Scenario Isolation & Leakage Audit (`s21`, `s24`, `s27`)

Programmatic scanning of all `.py`, `.ipynb`, `.yaml`, and `.json` files in `scripts/`, `src/`, `notebooks/`, `configs/`, and `tests/` found **32** references matching `21`/`s21`/`scenario_21`, **43** matching `24`/`s24`/`scenario_24`, **4** `test_episodes` loads, **5** `notebook_real_sample` loads, **17** scaler/Platt fits, and **5** `optuna` invocations.

### A. Verified Split Manifests & Zero Scenario Overlap

| Split Bundle (`data/splits/real_data/`) | Train Scenarios (Episodes / Rows / Blocked) | Val Scenarios (Episodes / Rows / Blocked) | Test Scenarios (Episodes / Rows / Blocked) | Cross-Split Overlap |
|---|---|---|---|---|
| `multimodal_6_scenarios` (V1) | `[17, 25]` (`9` eps, `148,549` rows, `3,611` blk) | `[20, 28]` (`5` eps, `128,078` rows, `3,427` blk) | **`[21, 24]`** (`3` eps, `60,000` rows, `1,501` blk) | **None (`[] / [] / []`)** |
| `multimodal_6_scenarios_v2` (V2) | `[17, 25]` (`9` eps, `148,549` rows, `3,611` blk) | `[20, 28]` (`5` eps, `128,078` rows, `3,427` blk) | **`[21, 24]`** (`3` eps, `60,000` rows, `1,501` blk) | **None (`[] / [] / []`)** |
| `all_11_scenarios_sensor` | `[17, 18, 19, 25, 26, 29]` (`25` eps, `608,549` rows, `16,604` blk) | `[20, 28]` (`5` eps, `128,078` rows, `3,427` blk) | **`[21, 24, 27]`** (`4` eps, `160,000` rows, `4,120` blk) | **None (`[] / [] / []`)** |
| `lidar2d_cache` (`scripts/run_lidar2d_benchmark.py`) | `[25, 26, 29]` (`3` eps, `45,000` rows, `958` blk) | `[28]` (`1` ep, `15,000` rows, `384` blk) | **`[24, 27]`** (`2` eps, `30,000` rows, `591` blk) | **None** |

### B. Stage-by-Stage Leakage Verification for Scenarios `21` and `24`

1. **Normalization (`fit_norm_stats`):** In `scripts/build_real_datasets.py:63` (`V1`) and `scripts/engineer_and_select_features.py:125` (`V2`), `fit_norm_stats` receives **only `tr_raw` (`[17, 25]` / `[17,18,19,25,26,29]`)**. Test scenarios `21, 24` only receive `apply_norm_stats` using train-fitted means/stds (`norm_stats.json` / `norm_stats_v2.json`). In `scripts/run_lidar2d_benchmark.py:237-239`, handcrafted stats `mu, sd` are likewise computed strictly on `Xf_tr` (`[25, 26, 29]`).
2. **Feature Engineering & Permutation Selection (`scripts/engineer_and_select_features.py`):** All V2 features are strictly causal backward differences/rolling stats (`diff`, `rolling`, `pct_change`, `shift(1)` tracking derivatives — zero future-lookahead). Feature ranking (`lines 137-146`) touches only `df_tr` (`[17,25]`) and `df_va` (`[20,28]`).
3. **Camera Detector / Tracker Ablation (`scripts/ablate_camera_perception.py`):** Although line 1 docstring mentions `(s20 / s21)`, line 96 (`pd.read_pickle("data/processed/real_data/scenario20_episodes.pkl")`) loads **only Scenario `20`** (`600` validation frames). **Scenario `21` was never touched.**
4. **Optuna HPO, Architecture Search, Early Stopping, Platt Calibration, and Threshold Selection (`scripts/run_advanced_fusion_and_optuna.py`):**
   - `IterA–F` (including all `16` Optuna TPE trials in `optuna_geosense_v2.db`) receive **only `tr_use_map` (`[17,25]`) and `va_use_map` (`[20,28]`)**.
   - `fit()` (`trainer.py:197`) fits Platt calibration strictly on `val`.
   - `tune_val_thresholds()` (`line 338`) and handoff threshold grid search `_tune_ho()` (`lines 431-433`) evaluate strictly on `va_v2`.
   - `te_v2` (`[21, 24]`) is loaded into `te_arr_use` (`line 315`) only after `best_tr` / `IterE` / `IterF` decisions are frozen.

### C. Identified Leakage / Selection Caveats (Explicitly Flagged)

1. **Isolated Notebook Pipeline (`scripts/export_notebook_real_csv.py` + Notebooks `02, 03, 08, 09`):** `export_notebook_real_csv.py:20` writes `20,000` rows from **`(21, 24)`** into `data/processed/real_data/notebook_real_sample.csv`. Notebooks `03_baselines.ipynb`, `08_temporal_fusion.ipynb`, and `09_evaluation_handoff.ipynb` chronologically split episodes *within* those `(21, 24)` recordings (`notebook_gru_metrics.json` `PR-AUC=0.5423`, `notebook_handoff_metrics.json` `65.74%`). **Risk assessment:** Does **not** leak into any main benchmark or Optuna checkpoint (`multimodal_6_scenarios*` / `all_11_scenarios_sensor` / `lidar2d`), because notebooks output solely to `notebook_*_metrics.json` and `checkpoints/real_data/notebook_gru_best.pt`. However, those notebook scores must never be compared against held-out scenario test scores.
2. **Epipolar Inspection (`scripts/validate_calibration_and_slam.py:86`):** Reads `30` raw RGB images from `s21` (`data/extracted/scenario21`) and `s32` to compute ORB epipolar residuals. Purely passive geometric sanity check; zero effect on any predictor.
3. **2D LiDAR Post-Hoc Highlighting Risk (`scripts/run_lidar2d_benchmark.py`):** While `Test=[24, 27]` did not leak into training, `lidar2d_polar_cnn_gru` achieved higher validation performance (`Val Mean AP = 0.5077`) than `lidar2d_bev_cnn_gru` (`Val Mean AP = 0.4959`), so highlighting `bev_cnn_gru` as the headline 2D LiDAR result reflects **post-hoc selection by held-out test metrics**, not validation ranking!

---

## Section 3 — 2D LiDAR Benchmark Audit (`s24` & `s27` Separate + Combined)

### A. Exact Reproducibility Diagnosis

- **Reported (`results/real_data/lidar2d/lidar2d_benchmark.json`):** `lidar2d_bev_cnn_gru` (`63,739` params, `Val Mean AP = 0.4959`) reported `0.5 s PR-AUC = 0.8034` (`ROC-AUC = 0.9711`), `1.0 s PR-AUC = 0.7536` (`ROC-AUC = 0.9044`, `F1 = 0.4921`, `ECE = 0.3427`), `2.0 s PR-AUC = 0.5207` (`ROC-AUC = 0.7443`), with thresholds `thr = 0.90` on all horizons.
- **Why Exact Numbers Did Not Bit-Reproduce (`Status: Implemented but not independently reproduced`):**
  1. `scripts/run_lidar2d_benchmark.py` **saves zero `.pt` weights and zero raw predictions**.
  2. All five models (`specs = [...]` at `lines 245-251`) are constructed **before `torch.manual_seed(42)` is called** (at `line 142` inside `train_eval_2d`), leaving initial model weights unseeded!
  3. CUDA fp16 `Conv2d` / `MaxPool2d` / `GRU` runs without `torch.backends.cudnn.deterministic = True` or `use_deterministic_algorithms`.
  4. **No Platt calibration** was applied (`ECE = 0.3427` in original run; `0.3375` in audit re-run), pushing uncalibrated positive probabilities high and clamping the validation threshold grid search at its upper bound (`thr = 0.90`).

### B. Re-Run Reproduction Metrics (Combined, `s24`, and `s27` Separately)

Using the identical cached `.npz` files (`data/features/real_data/lidar2d_cache/s{24..29}_lidar2d.npz`), identical instantiation order, and identical `train_eval_2d(seed=42, epochs=18)` loop (`Val Mean AP = 0.5929`, `val_thrs = [0.9, 0.9, 0.9]`):

| Scope | Horizon | Samples (`N`) | Positives (Prev.) | Reported PR-AUC (Orig) | Audit Re-Run PR-AUC | Audit Re-Run ROC-AUC | Prec | Recall | F1 | Conf. Matrix `[TN, FP, FN, TP]` | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **Combined (`s24+s27`)** | `0.5 s` | `29,391` | `583` (`1.98%`) | `0.8034` *(ROC `0.9711`)* | `0.6493` | `0.9364` | `0.6266` | `0.6792` | `0.6519` | `[28572, 236, 187, 396]` | `0.1180` | `0.0391` |
| **Combined (`s24+s27`)** | `1.0 s` | `29,391` | `1,291` (`4.39%`) | `0.7536` *(ROC `0.9044`)* | `0.6756` | `0.8671` | `0.8229` | `0.6228` | `0.7090` | `[27927, 173, 487, 804]` | `0.3375` | `0.2012` |
| **Combined (`s24+s27`)** | `2.0 s` | `29,391` | `2,556` (`8.70%`) | `0.5207` *(ROC `0.7443`)* | `0.4783` | `0.7184` | `0.9329` | `0.3263` | `0.4835` | `[26775, 60, 1722, 834]` | `0.4044` | `0.2755` |
| **`s24` Only** | `0.5 s` | `14,751` | `244` (`1.65%`) | *not reported* | `0.6681` | `0.9453` | `0.6266` | `0.5984` | `0.6122` | `[14420, 87, 98, 146]` | `0.1965` | `0.0559` |
| **`s24` Only** | `1.0 s` | `14,751` | `532` (`3.61%`) | *not reported* | **`0.6882`** | **`0.8849`** | `0.8065` | `0.6034` | `0.6903` | `[14142, 77, 211, 321]` | **`0.5661`** | `0.3638` |
| **`s24` Only** | `2.0 s` | `14,751` | `1,054` (`7.15%`) | *not reported* | `0.4967` | `0.7517` | `0.9256` | `0.3188` | `0.4742` | `[13670, 27, 718, 336]` | `0.6250` | `0.4568` |
| **`s27` Only** | `0.5 s` | `14,640` | `339` (`2.32%`) | *not reported* | `0.6872` | `0.9736` | `0.6266` | `0.7375` | `0.6775` | `[14152, 149, 89, 250]` | `0.0388` | `0.0222` |
| **`s27` Only** | `1.0 s` | `14,640` | `759` (`5.18%`) | *not reported* | **`0.7331`** | **`0.9291`** | `0.8342` | `0.6364` | `0.7220` | `[13785, 96, 276, 483]` | `0.1073` | `0.0372` |
| **`s27` Only** | `2.0 s` | `14,640` | `1,502` (`10.26%`) | *not reported* | `0.5925` | `0.8093` | `0.9379` | `0.3316` | `0.4899` | `[13105, 33, 1004, 498]` | `0.1822` | `0.0929` |

### C. Event-Level Detection Rate & False Alarms per Minute (`s24` vs `s27`)

Scoring all contiguous non-blocked windows of the cached episodes (`s24`: `61` events over `28.22 min`; `s27`: `85` events over `27.79 min`; total `146` events over `56.01 min`) through `simulate_handoff`:

| Scope | Policy Threshold | Detected / Total | Detection Rate | Late / Missed / Censored | False Alarms | FA / min | Outage Reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| **`s24`** | `thr = 0.90` *(Val F1)* | `57 / 61` | `93.44%` | `0 / 4 / 0` | `77` | `2.73` | `85.03%` |
| **`s27`** | `thr = 0.90` *(Val F1)* | `76 / 85` | `89.41%` | `0 / 9 / 0` | `80` | `2.88` | `83.14%` |
| **Combined** | `thr = 0.90` *(Val F1)* | **`133 / 146`** | **`91.10%`** | **`0 / 13 / 0`** | `157` | **`2.80`** | `83.93%` |
| **`s24`** | `thr = 0.50` *(uncalibrated)* | `61 / 61` | `100.00%` | `0 / 0 / 0` | `2,847` | **`100.90`** | **`-211.15%`** *(net degradation)* |
| **`s27`** | `thr = 0.50` *(uncalibrated)* | `81 / 85` | `95.29%` | `0 / 4 / 0` | `229` | `8.24` | `77.33%` |

Both held-out scenarios show strong discriminative capability (`0.6882` on `s24`, `0.7331` on `s27` at `1.0 s`), confirming the BEV spatial representation generalizes well above handcrafted summaries (`0.4065`). However, **severe miscalibration on `s24` (`ECE = 0.5661`)** makes `thr = 0.5` unusable (`100.9 FA/min`), proving Platt scaling and deterministic checkpoint saving are mandatory fixes before deployment.

---

## Section 4 — Multimodal Champion Audit & Optuna Selection Analysis

### A. 3-Seed Exact Reproduction & Checkpoint Storage Discrepancy

Re-evaluating saved checkpoints on `data/splits/real_data/multimodal_6_scenarios_v2/test_episodes.pkl` (`N = 58,464 / 58,454 / 58,431`):

- `champion_exported/model_state.pt` matches `champion_s0.pt`'s `state["best_state"]` **exactly (`max |diff| = 0.0`)** and stores exact Platt `(a, b)` in `model_spec.json` (`a=[2.1992, 2.0072, 1.7894]`, `b=[-3.7081, -3.2832, -2.2259]`).
- However, `src/geosense/models/trainer.py:192-197` saves `ckpt_path` **inside** the epoch loop (`model.state_dict()` = last epoch, plus `state["best_state"]` = best validation epoch) and fits `fit_platt(model, val)` **after** exiting the loop without re-saving `ckpt_path`. Consequently:
  1. `champion_s1.pt` and `champion_s2.pt` do **not** store Platt parameters on disk (only `state["best_state"]`).
  2. Loading top-level `ckpt["model"]` instead of `ckpt["state"]["best_state"]` yields degraded late-epoch weights (`Seed 0 y_1 PR-AUC` drops from **`0.7182`** down to **`0.5379`**!).

Loading `ckpt["state"]["best_state"]` across `s{0,1,2}` and refitting `fit_platt` strictly on `val_episodes.pkl` reproduces all 3-seed headline metrics **to 4 decimal places**:

| Seed | `Best Val Mean AP` (Ep) | `0.5 s` PR-AUC (ROC) | `1.0 s` PR-AUC (ROC) | `1.0 s` F1 (Thr) | `1.0 s` ECE / Brier | `2.0 s` PR-AUC (ROC) |
|---|---:|---:|---:|---:|---:|---:|
| **Seed 0** | `0.5847` (`8` ran) | `0.7763` (`0.9413`) | `0.7182` (`0.8994`) | `0.6942` (`0.30`) | `0.0062 / 0.0244` | `0.5539` (`0.7631`) |
| **Seed 1** | `0.5424` (`7` ran) | `0.7108` (`0.9428`) | `0.7142` (`0.9032`) | `0.6938` (`0.30`) | `0.0067 / 0.0251` | `0.5397` (`0.7276`) |
| **Seed 2** | `0.5515` (`10` ran) | `0.7665` (`0.9518`) | `0.6991` (`0.8943`) | `0.6590` (`0.20`) | `0.0074 / 0.0250` | `0.5151` (`0.7604`) |
| **3-Seed Mean ± Std** | — | **`0.7512 ± 0.0288`** (`0.9453 ± 0.0046`) | **`0.7105 ± 0.0082`** (`0.8990 ± 0.0036`) | `0.6823 ± 0.0165` | — | **`0.5363 ± 0.0160`** (`0.7504 ± 0.0161`) |

- **Per-Scenario Seed 0 (`y_1`):** `s21` (`N=19,206, pos=1,627, prev=8.47%`): `PR-AUC=0.6983`, `ROC=0.8754`, `F1=0.6705`, `CM=[17110, 469, 570, 1057]`. `s24` (`N=39,248, pos=1,528, prev=3.89%`): `PR-AUC=0.7534`, `ROC=0.9193`, `F1=0.7223`, `CM=[37550, 170, 568, 960]`.
- **Bootstrap 95% CI (Seed 0, `y_1`, `n_boot=300`, `seed=42`):** Recomputed `PR-AUC CI = [0.7005, 0.7318]` (`mean=0.7169`), `ROC-AUC CI = [0.8920, 0.9064]` (`mean=0.8988`) — exact match.

### B. Why `MoE + CNN-GRU` Was Selected Over Iteration C `Gated + TCN`

Inspection of `scripts/run_advanced_fusion_and_optuna.py` (`lines 219-288`), `experiment_registry.csv`, and `optuna_trials.csv` proves **why** `MoE + CNN-GRU` beat `Gated + TCN` in pipeline selection:

1. **Selection Metric:** Validation-only `Val Mean PR-AUC = (AP_0.5 + AP_1.0 + AP_2.0) / 3` across `Val = [s20, s28]`.
2. **Exact Validation Evidence (`experiment_registry.csv` & `optuna_trials.csv`):**
   - In **Iteration C** (run *outside* Optuna at fixed `d=48, bs=256, lr=1.5e-3, dropout=0.25, focal=0.0`), `iterC_gated_tcn` achieved **`Val Mean AP = 0.6010`** (`y_0.5=0.6611`, `y_1=0.6437`, `y_2=0.4982`, `Val Mean AUC = 0.8293`). By comparison, `iterC_moe_cnn_gru` at default hyperparameters scored `Val Mean AP = 0.5460` (`Val Mean AUC = 0.8137`).
   - In **Iteration D**, `study.optimize(..., n_trials=16)` sampled from `{gated, transformer, cross_attn, moe} x {gru, cnn_gru, tcn, ssm}`. Across all 16 trials (`t00–t15`), Optuna's TPE sampler **never once evaluated `(gated, tcn)`** (`optuna_trials.csv`: `gated` only appeared once in `t04` paired with `cnn_gru` at `0.5752`). Meanwhile, Optuna converged onto `moe + cnn_gru` (`7` trials), peaking at **Trial `#15` (`0.5835` Val Mean AP, `0.8295` Val Mean AUC, `0.0015` ECE)**.
   - Line 269 of `run_advanced_fusion_and_optuna.py` explicitly assigns `best_tr = study.best_trial` (**max strictly over Optuna Trials `0–15`, ignoring Iteration C**), then Iteration E (`iterE_focal15`, `Val Mean AP = 0.5847`, `Val Mean AUC = 0.8314`) promoted `MoE + CNN-GRU` to final 3-seed frozen test evaluation.
3. **Verdict:** No test data leaked into selection (`Status: Reproduced with qualification`), but `MoE + CNN-GRU` was **not** the global validation champion (`0.5847 < 0.6010` of un-tuned `iterC_gated_tcn`); it was the winner strictly within Optuna's 16-trial pool.

---

## Section 5 — Geometry & SLAM Provenance Audit

| Claim | Source Function (`validate_calibration_and_slam.py`) | Reported Metrics | Underlying Data Provenance | Ground Truth Origin & Physical Validity |
|---|---|---|---|---|
| **Intrinsic Calibration** | `validate_camera_and_extrinsics_unit_fixture` (`L24-44`) | `RMS = 0.1826 px`, `fx_rel_err = 0.2613%` | **Synthetic** (`8` projected `6x5` planar grid views at `640x480` + `N(0, 0.15 px)` noise) | Known `K_gt = [[520,0,320],[0,520,240],[0,0,1]]` — algorithmic solver verification only (`Simulation-only result`). |
| **LiDAR-Camera Extrinsics** | `validate_camera_and_extrinsics_unit_fixture` (`L45-59`) | `37/40` inliers, `RMSE = 0.4681 px`, `0.0483 deg`, `0.0047 m` | **Synthetic** (`40` random uniform 3D points + `0.35 px` noise + `3` `+45 px` outliers) | Known `(R_gt, t_gt)` (`12 deg` rot, `[0.35, -0.25, 0.45] m`) — solver verification only (`Simulation-only result`). |
| **Two-View Reconstruction** | `validate_camera_and_extrinsics_unit_fixture` (`L60-80`) | `RMSE = 0.3959 px`, `194` pts, depth unc `0.9721 m` | **Synthetic** (random `uint8` textured image warped by `M=[[1,0,-28],[0,1,4]]`) | Synthetic lateral shift (`Simulation-only result`). |
| **Real Epipolar & Static BS Proof** | `validate_real_roadside_stationarity_and_epipolar` (`L83-117`) | `s21`: `0.0 px` Sampson (`400/452` inliers); `s32`: `0.2746 px` (`641/746`); `s32 unit1` GPS std `0.0 m`, `unit2` path `1,127.56 m` | **Real DeepSense** (`s21`/`s32` `960x540` JPGs & `scenario32.pkl` GPS) | Directly measured on real sensors (`Independently reproduced`); confirms static `unit1` mount (zero camera baseline -> zero metric VO/SLAM possible on DeepSense BS cameras). |
| **Visual Odometry `ATE RMSE`** | `validate_moving_platform_visual_odometry` (`L120-153`) | **`ATE RMSE = 0.7359 m`**, `RPE = 0.4066 m`, `drift = 1.0804 m` (`17.93%` over `6.0259 m`) | **Synthetic** (`25`-frame crop translation across generated `1200x1600` textured poster canvas) | Known synthetic trajectory (`[0.25*k, 0.1*sin(k/3), 0]`) — **NOT measured on real DeepSense video** (`Simulation-only result`). |
| **Calibrated Camera-LiDAR Fusion & ORB-SLAM3** | `calibration_blocker_audit` & `ORBSLAM3Adapter` | `H = None`, `T_lidar_camera = None`, `orbslam3_binary_installed = false` | `0 / 33` raw ZIP archives contain intrinsics, checkerboards, extrinsics, or ORB-SLAM3 configs | Explicitly **`Blocked by missing data`**; zero fake calibration matrices fabricated. |

---

## Section 6 — Radar & 3D LiDAR Auxiliary vs Blockage Isolation Audit

- **Dataset Disjointness Verified:** Across all `33` DeepSense 6G archives, explicit blockage labels (`unit1_blockage`) exist **only** in `s16–21` and `s24–29` (none of which have 3D `.ply` LiDAR or Radar IQ). Conversely, `s09` (`(4,256,128)` `.mat` Radar + 2D LiDAR) and `s31–34` (`(4,256,250)` `.npy` Radar + `.ply` 3D LiDAR) contain **only `unit1_beam`, `unit1_max_pwr`, and `unit2` GPS** (`0` blockage labels).
- **Zero Supervised Blockage Claims:** Both `run_radar_and_lidar3d_pipeline.py` and `check_radar_lidar3d_domain.py` target **only** relative 3D/2D `unit2` range/XY localization and quantized `8`-sector `unit1_beam` classification (`(beam_index * 8) // 64`).
- **Diagnostic Observations (`radar_lidar3d_results.json` & `episode_split_diagnostics.json`):**
  1. **Episode-Grouped Disjoint Evaluation (`s31–34`, consistent mounting):** `lidar3d_voxel_beam8` reached **`48.76%` Top-1 / `65.42%` Top-2** (`Val=36.22%`) and `radar_cnn_gru_beam8` reached **`35.22%` Top-1 / `52.00%` Top-2** (`Val=28.11%`) vs `12.5%` uniform baseline (**`Auxiliary-task result only`**). However, **no `.pt` checkpoints were saved** for those episode-split beam models (saved checkpoints `radar_cnn_gru_s31_33.pt` and `lidar3d_voxel_bev_gru_s31_33.pt` are cross-scenario regression models only).
  2. **Cross-Scenario Generalization Failure (`Train=[31,33] -> Val=[34] -> Test=[32]`):** Every Radar and 3D-LiDAR single-target range regressor yielded **negative $R^2$ (`-0.0123` to `-0.9807`)** on `s32` (`MAE ~ 9.33–12.98 m` vs `11.08 m` GPS range std), zero-shot `s09` MAE was `47.64 m`, InfoNCE cross-modal retrieval Top-1 was `0.002` (`~1/512` random), and **both `radar_cnn_gru_beam8_cls` and `lidar3d_voxel_bev_beam8_cls` collapsed to identical scores (`Val acc = 0.3402`, `Test acc = 0.1027`, `Top-2 = 0.1424`)**, proving unaligned roadside deployments cannot transfer sector labels without extrinsic orientation registration.

---

## Section 7 — Handoff Simulator Audit, Lead-Time Distribution & Latency Sensitivity

### A. Simulator Reproduction & Explicit Assumptions (`src/geosense/decision/handoff.py`)

Evaluating `champion_exported` (`2c71fb00...`) on all `3` contiguous test episodes (`s21 + s24`, `138.7722 min`, `517` blockage events) reproduces the exact baseline:
- **Simulator Assumptions:**
  1. Reactive baseline outage per event: `min(duration, reactive_detect_delay_s + switch_delay_s)`, where defaults are `reactive_detect_delay_s = 0.10 s`, `switch_delay_s = 0.05 s` (`0.15 s` cap -> `77.472 s` over `517` events).
  2. Proactive triggers (`risk >= val_thr`, `cooldown_s = 0.5 s`, `candidate_available = True` everywhere) attributed within `[onset - 1.5 s, event_end]`: trigger **during** active blockage is masked (`r[blocked == 1] = 0.0` in `run_advanced_fusion_and_optuna.py:397`). Each trigger with `lead_time_s >= switch_delay_s` incurs `0.0 s` proactive outage (`success`), else `late`.
  3. Every unattributed trigger is charged **`false_alarm_interruption_s = 0.01 s`** (so `336` false alarms add `3.36 s` out of `14.610 s` total proactive outage).
  4. Thresholds are tuned strictly on `Val=[s20, s28]` (`5` episodes) maximizing validation `outage_reduction_s`.
  5. **Discrete-time trace simulation only** (`Simulation-only result`): assumes constant `switch_delay_s`, zero target-cell handoff failures (`candidate_available=True`), and zero packet-level PHY modeling.

### B. Reproduced Strategy Comparison & Lead-Time Distribution (`switch_delay_s = 0.05 s`)

| Strategy (`Val Thr`) | Success / 517 | Late | Missed | Triggers | FA (`FA/min`) | Outage (s) | Reduction (%) | Lead-Time (`min / p10 / p25 / med / mean / p75 / p90 / max`, s) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `reactive_baseline` (`0.50`) | `0` (`0.00%`) | `0` | `517` | `0` | `0` (`0.00`) | `77.472` | `0.00%` | — |
| `champion_fixed_0.50` (`0.50`) | `449` (`86.85%`) | `0` | `68` | `931` | `482` (`3.47`) | `15.020` | `80.61%` | `0.142 / 0.334 / 0.498 / 0.800 / 0.796 / 1.000 / 1.204 / 1.500` |
| **`champion_cost_tuned` (`0.65`)** | **`442` (`85.49%`)** | **`0`** | `75` | `778` | `336` (`2.42`) | **`14.610`** | **`81.14%`** | **`0.111 / 0.332 / 0.426 / 0.750 / 0.722 / 1.000 / 1.200 / 1.500`** |
| `champion_reliability_hysteresis` (`0.50`) | `435` (`84.14%`) | `0` | `82` | `763` | **`328` (`2.36`)** | `15.541` | `79.94%` | `0.111 / 0.222 / 0.400 / 0.667 / 0.666 / 0.889 / 1.102 / 1.498` |
| `oracle_upper_bound` (`0.50`) | `515` (`99.61%`) | `0` | `2` | `515` | `0` (`0.00`) | `0.300` | `99.61%` | `0.166 / 0.336 / 0.400 / 0.444 / 0.422 / 0.445 / 0.498 / 0.500` |

### C. Handoff Latency Sensitivity Sweep (`switch_delay_s` from `0.02 s` to `0.20 s`)

Holding all predictions and validation-tuned thresholds fixed while sweeping physical handoff switching latency `switch_delay_s`:

| `switch_delay_s` | Reactive Outage (s) | `cost_tuned`: Success / Late / Missed | `cost_tuned`: Outage (s) / Red (%) | `rel_hysteresis`: Success / Late / Missed | `rel_hysteresis`: Outage (s) / Red (%) |
|---:|---:|---|---:|---|---:|
| **`0.02 s`** | `62.022` | `442 / 0 / 75` (`85.49%`) | `12.360 s` / `80.07%` | `435 / 0 / 82` (`84.14%`) | `13.111 s` / `78.86%` |
| **`0.05 s`** *(default)* | `77.472` | `442 / 0 / 75` (`85.49%`) | `14.610 s` / `81.14%` | `435 / 0 / 82` (`84.14%`) | `15.541 s` / `79.94%` |
| **`0.10 s`** | `103.222` | `442 / 0 / 75` (`85.49%`) | `18.360 s` / `82.21%` | `435 / 0 / 82` (`84.14%`) | `19.591 s` / `81.02%` |
| **`0.15 s`** | `122.664` | `440 / 2 / 75` (`85.11%`) | `19.601 s` / `84.02%` | `431 / 4 / 82` (`83.37%`) | `21.240 s` / `82.68%` |
| **`0.20 s`** | `141.247` | `426 / 16 / 75` (`82.40%`) | `21.179 s` / `85.01%` | `413 / 22 / 82` (`79.88%`) | `23.256 s` / `83.54%` |

- Because the champion's earliest triggers occur down to `lead_time_s = 0.111 s` (`1` frame @ `9.01 Hz`), zero late triggers occur for `switch_delay_s <= 0.10 s`. Once `switch_delay_s >= 0.15 s`, late triggers appear (`2 -> 16` for `cost_tuned`; `4 -> 22` for `rel_hysteresis`), eroding success rate (`85.49% -> 82.40%`), while absolute proactive outage grows (`12.360 s -> 21.179 s`) even as relative outage savings rise due to the steeper `reactive_outage` baseline.

---

## Section 8 — Summary Audit Matrix & Machine-Readable Registry

Machine-readable CSV companion saved at [FINAL_INDEPENDENT_AUDIT.csv](FINAL_INDEPENDENT_AUDIT.csv) covering `19` claims (`C01–C19`) under the strict `7`-status taxonomy:

- **`Independently reproduced` (`6`):** `C04` (`drop_vision`), `C05` (`full_gated_gru` 3-seed), `C06` (`all11_sensor_concat_gru`), `C09` (camera `ByteTrack`), `C10` (feature selection V2), `C13` (real `s21/s32` epipolar & GPS stationarity).
- **`Reproduced with qualification` (`5`):** `C01–C03` (Multimodal Champion 3-seed, Platt omission in `s1/s2` checkpoints & Optuna-only winner), `C17` (isolated notebook metrics on `s21+s24`), `C18` (`MoE+CNN-GRU` vs `IterC Gated+TCN` validation selection).
- **`Implemented but not independently reproduced` (`1`):** `C07` (2D LiDAR BEV `0.8034 / 0.7536 / 0.9044` — missing saved checkpoint/prediction + unseeded initialization + nondeterministic CUDA fp16).
- **`Auxiliary-task result only` (`1`):** `C11` (3D LiDAR & Radar `8`-sector beam / range models on `s31–34`).
- **`Simulation-only result` (`3`):** `C08` (proactive handoff `81.14%`), `C14` (synthetic calibration & SfM fixtures), `C16` (synthetic textured-canvas `VisualOdometry` `ATE = 0.7359 m`).
- **`Not demonstrated` (`1`):** `C19` (real calibrated 3D world-frame camera-LiDAR-Radar blockage fusion).
- **`Blocked by missing data` (`2`):** `C12` (supervised Radar/3D-LiDAR blockage dataset), `C15` (real camera intrinsics & LiDAR-camera extrinsics `0/33`).

---

## Reproducibility Hardening Recommendations (For Future Runs — Untouched in Current Audit)

1. Persist `model.calibration` and `state["best_state"]` directly inside every `.pt` checkpoint (or export every seed via `export_model`) and save frozen test prediction arrays (`probs.npy`, `y_true.npy`, `meta.npy`).
2. Seed model instantiation in `scripts/run_lidar2d_benchmark.py` and `scripts/check_radar_lidar3d_domain.py`, save checkpoints (`lidar2d_bev_cnn_gru.pt`, episode-split beam models), and apply validation-only Platt scaling before handoff or thresholding.
3. Expand Optuna search budget to include `(gated, tcn)` (and evaluate top Iteration C candidates systematically across `d`, `lr`, and `focal_gamma`) before crowning a global validation champion.
