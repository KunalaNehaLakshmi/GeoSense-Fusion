# Phase 26 Modality Subset Ablation & Perturbation Robustness Report (`PHASE26_ABLATION_AND_ROBUSTNESS_REPORT.md`)

**Sources:** `../results/real_data/phase26/phase9_to_12/phase9_to_12_results.json`, `PHASE26_MODEL_COMPARISON.csv`, and `PHASE26_EVENT_LEVEL_EVALUATION.csv`.

---

## 1. Systematic 7-Subset Modality Ladder (`T = 27`, `focal_g1.5`, Seed 0)

Every modality subset was evaluated under an identical `T = 27` causal window & `focal_g1.5` training budget (`phase11_7subsets`):

| Subset | Modalities Active | Val `y_1` | Test `y_1` | Test `y_0.5 / y_2` | Test Handoff (FA/min, Det, Sim OutRed) |
|---|---|---:|---:|---|---|
| `p11_1_power_only` | Power-64 only | 0.1203 | 0.1331 | `0.1697 / 0.1748` | `3.58 FA/min, 46.8%, 40.44%` |
| **`p11_2_cam_traj_only`** | **Camera Track+LOS + VisionV2** | **0.6328** | **0.7135** | **`0.7764 / 0.5345`** | `2.98 FA/min, 86.3%, 80.91%` |
| `p11_3_cam_plus_power` | Camera + Power-64 | 0.5864 | 0.6916 | `0.7577 / 0.5118` | `3.20 FA/min, 87.0%, 81.30%` |
| `p11_4_cam_plus_lidar` | Camera + 2D LiDAR BEV | 0.6321 | 0.7012 | `0.7565 / 0.5086` | `3.34 FA/min, 86.3%, 80.28%` |
| `p11_5_power_plus_lidar` | Power + LiDAR (BEV absent on MM6 `s17/21`) | 0.0634 | 0.0632 | `0.1107 / 0.1119` | `0.00 / 0.0% / 0.0%` |
| `p11_6_cam_pwr_lidar` | Camera + Power + LiDAR (unmasked raw fuse) | 0.5830 | 0.6014 | `0.6415 / 0.4928` | `23.02 FA/min, 87.2%, 45.98%` |
| `p11_7_full_geom_fusion` | Full `GeomAwareMultiObjectFusion` (`focal_g1.5`) | 0.6089 | 0.6792 | `0.7723 / 0.5094` | `3.41 FA/min, 86.1%, 79.95%` |

### 3-Seed Confirmation & Locked Holdout Check (`p11_2` vs `p11_7`, `focal_g1.5`)
- **`p11_2_cam_traj_only_ens3`:** Val `y_1 = 0.6417` (`0.6328, 0.6369, 0.6358`), Test `y_1 = 0.7194 [0.6913, 0.7452]`, **Locked `[18, 29]` `y_1 = 0.7223 [0.7074, 0.7373]`** (`s18 = 0.7337, s29 = 0.6947`), Locked Sim OutRed **`85.21%` @ `4.80 FA/min`**.
- **`p11_7_full_geom_fusion_ens3`:** Val `y_1 = 0.6138` (`0.6089, 0.6095, 0.5931`), Test `y_1 = 0.6788`, Locked `[18, 29]` `y_1 = 0.6812 [0.6403, 0.7159]` (`s18 = 0.7264, s29 = 0.6017`), Locked Sim OutRed `80.38%` @ `8.22 FA/min`.
- **Crucial Lesson:** Compare `p11_2` (`focal_g1.5`) vs `p26_geom_fusion_p4_ens3` (`wbce`): when trained with `focal_g1.5`, simpler camera-only trajectory modeling beats multimodal fusion (`0.7223` vs `0.6812` on `[18, 29]`) because heterogeneous missing Power/LiDAR shifts don't destabilize focal gradients; under `wbce`, multimodal `p26_geom_fusion_p4_ens3` remains strongest on Test (`0.7381`) and `y_2` (`0.5603`).

---

## 2. Test-Time Sensor Dropout, Jitter & Feature-Group Ablations (`p11_7_full_geom_fusion_ens3`)

Evaluated cleanly on MM6 Test `[21, 24]` (`s21` Day, `s24` Night):

| Perturbation / Feature Ablation | All Test `y_1` | `Delta` vs Clean | `y_1` F1 | `s21` (Day) `y_1` | `s24` (Night) `y_1` | Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| **`clean` baseline** | **0.6788** | `0.0000` | 0.5678 | 0.7231 | 0.6721 | Reference multimodal operating point |
| `jitter_0.10` (`10%` box/feat noise) | 0.6710 | `-0.0078` | 0.4932 | 0.7108 | 0.6622 | Graceful `-0.8%` PR-AUC drop |
| `jitter_0.25` (`25%` box/feat noise) | 0.6305 | `-0.0483` | 0.3661 | 0.6985 | 0.6018 | Night `s24` loses `-0.070` when noisy |
| `drop_power` (zero RF branch) | 0.6852 | `+0.0064` | 0.2337 | 0.7269 | 0.6863 | Ranking robust, but uncalibrated threshold crashes (`F1=0.2337`)! |
| `drop_lidar` (zero LiDAR branch) | **0.7089** | **`+0.0301`** | **0.7279** | 0.7231 | **0.6856** | **Confirms partial LiDAR branch (`s25` only in Train) adds cross-scene noise in `p11_7`** |
| `drop_cam` (zero Camera/Vision) | **0.0663** | **`-0.6125`** | 0.0649 | 0.1111 | 0.0660 | Confirms near-total reliance on vision at `>= 1 s` |
| `ablate_geom_corr` | 0.6813 | `+0.0025` | 0.6217 | 0.7236 | 0.6666 | Slight Night drop (`-0.0055`); implicit coords partially compensate |
| `ablate_vel_tti` | 0.6648 | **`-0.0140`** | 0.5467 | 0.7022 | 0.6496 | Velocity + TTI drop hurts Day (`-0.021`) & Night (`-0.023`) equally |
| `ablate_track_cont` | 0.6756 | `-0.0032` | 0.5686 | 0.7183 | 0.6742 | Track age/uncertainty helps Day slightly (`-0.0048`) |
| `ablate_opt_flow` | 0.6658 | **`-0.0130`** | 0.4731 | 0.7276 | 0.6543 | Optical flow drop hurts Night `s24` (`-0.018`) & threshold F1 (`-0.095`) |
