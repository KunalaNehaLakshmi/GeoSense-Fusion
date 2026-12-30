# Phase 25 Advanced Generalization & Robustness Report (Part 10)

**Script:** [phase25_stage_g_robustness.py](../scripts/phase25_stage_g_robustness.py)  
**Artifact:** [stage_g_robustness.json](../results/real_data/phase25/stage_g_robustness.json)  
**Uncertainty Method:** `20`-block chronological bootstrap (`300` resamples, 95% CI) + explicit per-scenario / weakest-scenario reporting on held-out Test sets (`horizon = 1s`, Seed 0 finalists).

---

## 1. Power-Only 64-Beam Finalist (`p25_feat_hybrid_tcn`, ALL11 Test `[21, 24, 27]`)

| Condition | Combined `y_1` PR-AUC | 20-Block 95% CI | `s21` | `s24` | `s27` | Weakest Scenario |
|---|---:|---|---:|---:|---:|---:|
| **Clean** | **0.3645** | `[0.3319, 0.3936]` | 0.2658 | 0.3311 | 0.4057 | 0.2658 (`s21`) |
| `drop_15pct` (timestep dropout) | 0.3057 | `[0.2776, 0.3345]` | 0.2316 | 0.2582 | 0.3482 | 0.2316 (`s21`) |
| `drop_30pct` (timestep dropout) | 0.2515 | `[0.2307, 0.2743]` | 0.1875 | 0.2198 | 0.2876 | 0.1875 (`s21`) |
| `half_cadence` (2x slower update) | 0.2124 | `[0.1832, 0.2422]` | 0.1494 | 0.1695 | 0.2482 | 0.1494 (`s21`) |
| `noise_0.25` (Gaussian sigma=0.25) | 0.1104 | `[0.0965, 0.1241]` | 0.0881 | 0.0840 | 0.1309 | 0.0840 (`s24`) |
| `noise_0.50` (Gaussian sigma=0.50) | 0.0845 | `[0.0769, 0.0924]` | 0.0860 | 0.0602 | 0.0978 | 0.0602 (`s24`) |

**Diagnostic Insight:** Power-64 predictions depend on fine-amplitude pre-blockage Fresnel/diffraction ripples (`~0.1–0.3` sigma); unsmoothed Gaussian noise at `0.25–0.50` sigma obscures those temporal derivatives (`0.3645 -> 0.1104`), highlighting an important deployment boundary condition if RF receivers experience severe uncorrelated thermal noise without temporal filtering.

---

## 2. MM6 Multimodal Finalist (`mm6_p25_gated_tcn`, Test `[21, 24]`)

| Condition | Combined `y_1` PR-AUC | 20-Block 95% CI | `s21` | `s24` | Weakest Scenario |
|---|---:|---|---:|---:|---:|
| **Clean** | **0.7169** | `[0.6825, 0.7601]` | 0.7374 | 0.7183 | 0.7183 (`s24`) |
| `drop_power` (modality absent) | 0.7168 | `[0.6830, 0.7590]` | 0.7321 | 0.7285 | 0.7285 (`s24`) |
| `drop_lidar_2d` (modality absent) | 0.7015 | `[0.6685, 0.7322]` | 0.7374 | 0.6675 | 0.6675 (`s24`) |
| `cam_miss_30pct` (30% YOLO misses) | 0.6847 | `[0.6459, 0.7337]` | 0.7095 | 0.6959 | 0.6959 (`s24`) |
| `drop_15pct` (15% frame drop) | 0.6816 | `[0.6472, 0.7257]` | 0.7025 | 0.6791 | 0.6791 (`s24`) |
| `noise_0.25` (Gaussian sigma=0.25) | 0.6815 | `[0.6498, 0.7154]` | 0.7037 | 0.6769 | 0.6769 (`s24`) |
| `half_cadence` | 0.6000 | `[0.5555, 0.6501]` | 0.6164 | 0.6085 | 0.6085 (`s24`) |
| `noise_0.50` | 0.5554 | `[0.5257, 0.5813]` | 0.6211 | 0.5218 | 0.5218 (`s24`) |
| `drop_vision` (camera completely failed) | **0.1670** | `[0.1115, 0.2651]` | 0.1434 | 0.2489 | 0.1434 (`s21`) |

**Key Finding:** MM6 maintains `0.68+` PR-AUC across `30%` YOLO detector misses, `15%` frame drop, `0.25` Gaussian noise, and full loss of Power or 2D LiDAR. Only complete camera failure collapses MM6 (`0.1670`) because optical flow (`vis_flow_*`) still preserves partial motion cues when YOLO misses `30%` of frames.

---

## 3. 2D LiDAR BEV Robustness: Phase 25 Winner vs Preserved Phase 22 Baseline (`[24, 27]`)

| Condition | Phase 25 `p25_corridor_bev_gru` (`s24` / `s27`) | 20-Block 95% CI | Phase 22 `lidar2d_bev_cnn_gru` (`s24` / `s27`) | Δ Robustness (`P25 - P22`) |
|---|---:|---|---:|---:|
| **Clean** (`s0`) | `0.7260` (`0.7775` / `0.7152`) | `[0.6262, 0.7880]` | `0.7394` (`0.7501` / `0.7532`) | `-0.0134` *(3-seed P25 wins `0.7527 vs 0.6757`)* |
| `half_cadence` | `0.6764` (`0.7047` / `0.6819`) | `[0.5716, 0.7417]` | **`0.6866`** (`0.6678` / `0.7169`) | `-0.0102` |
| **`drop_20pct` BEV cells** | **`0.6515`** (`0.6345` / `0.6930`) | `[0.5589, 0.7130]` | `0.6224` (`0.5697` / `0.6966`) | **`+0.0291`** |
| **`noise_0.25` (`std=0.15`)** | **`0.5968`** (`0.5657` / `0.6359`) | `[0.4979, 0.6633]` | `0.5299` (`0.4960` / `0.5568`) | **`+0.0669`** |
| **`drop_40pct` BEV cells** | **`0.4605`** (`0.4014` / `0.6224`) | `[0.3741, 0.5272]` | `0.4222` (`0.4298` / `0.6087`) | **`+0.0383`** |

**Conclusion:** Explicit range/azimuth corridor coordinates + spatial dropout in `p25_corridor_bev_gru` improve robustness across sparse returns (`+0.0291` to `+0.0383`) and LiDAR sensor noise (`+0.0669`).

---

## 4. ALL11 Finalist (`all11_spatial_p64_lidar_res`, Test `[21, 24, 27]`)

| Condition | Combined `y_1` PR-AUC | 20-Block 95% CI | `s21` (`no_lid`) | `s24` | `s27` | Weakest Scenario |
|---|---:|---|---:|---:|---:|---:|
| **Clean** | **0.6059** | `[0.5252, 0.6673]` | **0.3109** | **0.5932** | **0.6981** | 0.3109 (`s21`) |
| `drop_15pct` | 0.5127 | `[0.4357, 0.5775]` | 0.2755 | 0.4702 | 0.6238 | 0.2755 (`s21`) |
| `half_cadence` | 0.4588 | `[0.3757, 0.5193]` | 0.1501 | 0.4321 | 0.5502 | 0.1501 (`s21`) |
| `noise_0.25` | 0.3846 | `[0.2950, 0.4518]` | 0.0881 | 0.3455 | 0.4785 | 0.0881 (`s21`) |
| **`drop_lidar_forced`** | **0.3354** | `[0.3129, 0.3642]` | **0.3109** | **0.3165** | **0.3751** | **0.3109 (`s21`)** |

**Standout Resilience:** Under total LiDAR outage (`drop_lidar_forced`), Phase 25 `all11_spatial_p64_lidar_res` falls back gracefully on every scenario (`s21=0.3109`, `s24=0.3165`, `s27=0.3751`, `CI [0.3129, 0.3642]`), eliminating the `0.18–0.20` single-branch collapse seen in Phase 24.
