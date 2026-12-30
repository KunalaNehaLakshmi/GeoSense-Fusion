# Phase 26 Trajectory Model Comparison & History Sweep (`PHASE26_TRAJECTORY_MODEL_REPORT.md`)

**Sources:** `../src/geosense/models/trajectory_models.py`, `../results/real_data/phase26/phase2_3_4/phase2_3_4_results.json`, `../results/real_data/phase26/phase2_3_4/p4_champion_final_eval.json`, and `PHASE26_MODEL_COMPARISON.csv`.

---

## 1. Fair 7-Architecture Comparison (Identical `T = 10` Windows, `ds20`, Seed 0)

All 7 architectures were trained under the exact same Train `[17, 25]`, Val `[20, 28]`, Test `[21, 24]` splits with Val-selected Platt calibration (`phase2_3_4_results.json`):

| Architecture | Params | Val `y_0.5` | Val `y_1` | Val `y_2` | Val Mean | Test `y_0.5` | Test `y_1` | Test `y_2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_frame_summary_gru` | 15,363 | 0.6765 | 0.6354 | — | 0.5960 | 0.7583 | 0.6979 | 0.5310 |
| `2_per_obj_gru` | 16,278 | 0.5423 | 0.5041 | — | 0.4901 | 0.6172 | 0.5779 | 0.4709 |
| `3_per_obj_causal_tcn` | 30,390 | 0.5444 | 0.5031 | — | 0.4901 | 0.6084 | 0.5719 | 0.4686 |
| `4_traj_transformer` | 40,708 | 0.5639 | 0.5248 | — | 0.5072 | 0.6469 | 0.5905 | 0.4803 |
| `5_object_set_temporal` | 21,411 | 0.6651 | 0.6352 | — | 0.5920 | 0.7441 | 0.6998 | 0.5274 |
| `6_geom_aware_traj_tcn` | 59,289 | 0.6618 | 0.6250 | — | 0.5871 | 0.7326 | 0.6805 | 0.5216 |
| **`7_geom_multi_obj_fusion`** | **111,469** | 0.6630 | **0.6382** | — | **0.5927** | **0.7614** | **0.7309** | **0.5484** |

### Architectural Takeaways
- **Object-only models (`2`, `3`, `4`) lose ~`0.11–0.13` PR-AUC (`0.50–0.52` Val `y_1`)** compared to architectures incorporating scene-level LOS context & global cues (`1`, `5`, `6`, `7`). Why: at `95%` Night zero-track frames (`s24/25`), per-object slots are mostly masked zero, leaving zero fallback without frame-level interaction/vision context. (Paired `6_geom_aware_traj_tcn` vs `1_frame_summary_gru` at `T=10` confirmed `-0.0174 [-0.0320, -0.0052]`, before expanding `T`.)
- **Fusing per-object causal geometry with gated global Vision/Power/LiDAR (`7_geom_multi_obj_fusion`)** gives the single strongest jump (`Test y_1 = 0.7309`, `y_2 = 0.5484`), because explicit `Noisy-OR` trajectory heads shine when objects are tracked while global gated vision/motion covers dim/far-night targets.

---

## 2. Causal History Window Sweep (`1 s / 3 s / 5 s`, `T = 10 / 27 / 45` Frames)

| Architecture | History `T` | Val Mean PR-AUC | Val `y_0.5 / y_1 / y_2` | Test `y_0.5 / y_1 / y_2` |
|---|---:|---:|---:|---:|
| `6_geom_aware_traj_tcn` | 10 (`~1 s`) | 0.5871 | `0.6618 / 0.6250 / —` | `0.7326 / 0.6805 / 0.5216` |
| `6_geom_aware_traj_tcn` | 27 (`~3 s`) | 0.5887 | `0.6548 / 0.6337 / —` | `0.7453 / 0.6974 / 0.5238` |
| `6_geom_aware_traj_tcn` | **45 (`~5 s`)** | **0.5970** | `0.6647 / 0.6430 / —` | `0.7399 / 0.6935 / 0.5197` |
| `7_geom_multi_obj_fusion` | 10 (`~1 s`) | 0.5927 | `0.6630 / 0.6382 / —` | **`0.7614`** / **`0.7309`** / **`0.5484`** |
| **`7_geom_multi_obj_fusion`** | **27 (`~3 s`)** | **0.5968** | `0.6670 / 0.6444 / —` | `0.7536 / 0.7186 / 0.5420` |
| `7_geom_multi_obj_fusion` | 45 (`~5 s`) | 0.5950 | `0.6535 / 0.6459 / —` | `0.7049 / 0.7161 / 0.5446` |

- Extending history from `1 s` (`T=10`) to `3–5 s` (`T=27–45`) strictly improved **Validation `y_1`** (`+0.0180` for Model `6`, `+0.0077` for Model `7`), confirming Phase 1 diagnosis #4 (`T=10` clipped `9–12 Hz` trajectories to `<1.1 s`).
- Beyond `3 s` (`T=45`), Model `7` Val mean plateaued (`0.5968 -> 0.5950`) and Test `y_0.5` dropped (`0.7536 -> 0.7049`), making `T=27` (`~3 s` at 9 Hz) the sweet spot.

---

## 3. 3-Seed Confirmation & Frozen Phase 4 Ensemble (`p26_geom_fusion_p4_ens3`)

| Model (`3 seeds`) | Val `y_1` Mean ± Std | Test `y_1` Mean ± Std | Locked Holdout `[18, 29]` `y_1` |
|---|---|---|---|
| `1_frame_summary_gru (T=10)` | `0.6361 ± 0.0040` | `0.6966 ± 0.0032` | — |
| `6_geom_aware_traj_tcn (T=45)` | `0.6394 ± 0.0045` | `0.6953 ± 0.0026` | — |
| `7_geom_multi_obj_fusion (T=27)` | **`0.6532 ± 0.0069`** (`0.6444, 0.6542, 0.6611`) | **`0.7264 ± 0.0058`** (`0.7186, 0.7280, 0.7325`) | — |
| **`p26_geom_fusion_p4_ens3` (3-seed avg)** | **`0.6640`** (`95% CI [0.5136, 0.7831]`, `ECE=0.0052`) | **`0.7381`** (`95% CI [0.7051, 0.7741]`, `s21=0.6975, s24=0.8099`) | **`0.7174`** (`95% CI [0.7045, 0.7312]`, `s18=0.7155, s29=0.7362`, `y_2=0.5603`) |

### Paired Block-Bootstrap Comparisons on MM6 Test `[21, 24]`
- `p26_geom_fusion_p4_ens3` vs Phase 22 `mm6_all_gated_tcn_d48` `s0`: `y_0.5 = +0.0247 [+0.0131, +0.0447]`, **`y_1 = +0.0361 [+0.0163, +0.0660]`**, `y_2 = +0.0235 [+0.0029, +0.0506]` — **statistically significant across every horizon (`excludes_zero = true`)**.
- vs Phase 22 `mm6_all_gated_tcn_d48` `ens3`: `y_1 = +0.0021 [-0.0232, +0.0331]`, `y_2 = +0.0197 [-0.0074, +0.0483]`.
- vs Phase 25 `cam_p25_ms_attn` `ens3`: **`y_1 = +0.0360 [+0.0004, +0.0794]`** (`excludes_zero = true`).
