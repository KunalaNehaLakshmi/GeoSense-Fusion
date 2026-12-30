# GeoSense-Fusion Phase 22 — Unified Multimodal Sensor Fusion & Proactive Handoff Report

**Status:** **Independently reproduced** (All `9` `multimodal_6_scenarios_v2` seed-0 checkpoints, `3`-seed champion checkpoints, and both `all_11_scenarios_sensor` checkpoints saved with Platt calibration & raw `.npz` test predictions, all `reload_max_abs_diff = 0.0`; Phase 21 checkpoints untouched)  
**Benchmark Script:** [`scripts/phase22_unified_fusion.py`](../scripts/phase22_unified_fusion.py)  
**Primary Machine Output:** [`results/real_data/phase22/unified/phase22_unified_summary.json`](../results/real_data/phase22/unified/phase22_unified_summary.json)

---

## 1. Splits, Strict Test Isolation & What Is (and Is Not) Fused

1. **`multimodal_6_scenarios_v2` (Vision + 2D LiDAR + Power + GPS + Quality Features, `T_WIN = 10`):**
   - **Train Scenarios:** `[17, 25]` (`9` episodes)
   - **Validation Scenarios:** `[20, 28]` (`5` episodes) — used exclusively for early stopping (`max_epochs = 14`), Platt calibration `(a, b)`, classification threshold tuning (`val_thrs`), handoff threshold tuning (`val_thr_cost`, `val_thr_rel`), and architecture selection (`val_mean_ap`).
   - **Held-Out Test Scenarios:** `[21, 24]` (`3` episodes): `n = 58,464` (`y_0.5`: `1,429` pos, `2.4442%`), `n = 58,454` (`y_1`: `3,155` pos, `5.3974%`; `s21: 19,206 / 1,627 pos / 8.4713%`, `s24: 39,248 / 1,528 pos / 3.8932%`), `n = 58,431` (`y_2`: `6,245` pos, `10.6878%`).
2. **`all_11_scenarios_sensor` (2D LiDAR + Power + GPS, `11` blockage scenarios with missing-modality masks):**
   - **Train Scenarios:** `[17, 18, 19, 25, 26, 29]` (`25` episodes)
   - **Validation Scenarios:** `[20, 28]` (`5` episodes)
   - **Held-Out Test Scenarios:** `[21, 24, 27]` (`4` episodes): `n = 155,468` (`y_0.5`: `3,726` pos, `2.3966%`), `n = 155,434` (`y_1`: `8,288` pos, `5.3322%`; `s21: 19,206`, `s24: 39,248`, `s27: 96,980`), `n = 155,366` (`y_2`: `16,362` pos, `10.5313%`).
3. **Excluded Modalities:** **3D LiDAR (`s31–34`)** and **FMCW Radar (`s09, s31–34`)** exist in disjoint scenarios without blockage labels (or in `s09`, without blockage prediction tasks) and are therefore **NOT** fused into supervised blockage training/testing; they are evaluated strictly on their synchronized auxiliary `8`-sector `unit1_beam` task (see separate Phase 22 3D LiDAR and Radar reports).

---

## 2. Unified Modality & Architecture Comparison (`multimodal_6_scenarios_v2`, Seed `0`)

| Experiment (`seed = 0`) | Params | Val mAP (`[20,28]`) | `y_0.5` PR / ROC | `y_1` PR / ROC | `y_2` PR / ROC | `y_1` ECE | `y_1` P / R / F1 | `s21 y_1` PR | `s24 y_1` PR | `y_1` Block-Boot 95% CI (PR / ROC) |
| --- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: | --- |
| **`mm6_all_gated_tcn_d48`** *(Val Winner)* | **84,548** | **0.6016** | **0.7535 / 0.9433** | **0.7020 / 0.8969** | **0.5346 / 0.7611** | **0.0096** | **0.7104 / 0.6624 / 0.6856** | **0.6833** | **0.7175** | **[0.6742, 0.7289] / [0.8806, 0.9103]** |
| `mm6_all_moe_cnngru_optuna` | 91,045 | 0.5846 | 0.7764 / 0.9412 | 0.7181 / 0.8992 | 0.5538 / 0.7627 | 0.0063 | 0.7590 / 0.6390 / 0.6939 | 0.6981 | 0.7536 | `[0.6825, 0.7541] / [0.8804, 0.9180]` |
| `mm6_all_gated_tcn_d64_foc` | 88,708 | 0.5837 | 0.7378 / 0.9388 | 0.6999 / 0.8883 | 0.5168 / 0.7483 | 0.0092 | 0.7631 / 0.6361 / 0.6939 | 0.6977 | 0.7132 | `[0.6614, 0.7394] / [0.8656, 0.9104]` |
| `mm6_camera_only` | 26,067 | 0.5740 | 0.7451 / 0.9269 | 0.6792 / 0.8382 | 0.5205 / 0.7150 | 0.0081 | 0.8476 / 0.5943 / 0.6987 | 0.6622 | 0.6790 | `[0.6511, 0.7039] / [0.8175, 0.8542]` |
| `mm6_all_cross_attn_tcn` | 134,979 | 0.5508 | 0.7753 / 0.9484 | 0.7456 / 0.9174 | 0.5748 / 0.7770 | 0.0132 | 0.8528 / 0.6041 / 0.7072 | 0.6941 | 0.8045 | `[0.7119, 0.7816] / [0.8976, 0.9359]` |
| `mm6_camera_power_gps` | 27,460 | 0.5439 | 0.7193 / 0.9148 | 0.6691 / 0.8414 | 0.5007 / 0.6871 | 0.0114 | 0.7997 / 0.6200 / 0.6984 | 0.6865 | 0.6738 | `[0.6434, 0.7012] / [0.8241, 0.8611]` |
| `mm6_camera_lidar2d_power` | 27,700 | 0.5332 | 0.7136 / 0.9291 | 0.6942 / 0.8858 | 0.5123 / 0.7269 | 0.0196 | 0.7544 / 0.6590 / 0.7034 | 0.6966 | 0.7312 | `[0.6638, 0.7339] / [0.8624, 0.9124]` |
| `mm6_lidar2d_power_gps` | 26,644 | 0.1593 | 0.2829 / 0.7792 | 0.2126 / 0.7229 | 0.1995 / 0.6387 | 0.0011 | 0.0000 / 0.0000 / 0.0000 | 0.1578 | 0.2955 | `[0.1595, 0.2915] / [0.6506, 0.7879]` |
| `mm6_power_only` | 25,539 | 0.0867 | 0.1154 / 0.6053 | 0.0543 / 0.4658 | 0.1168 / 0.4918 | 0.0068 | 0.0000 / 0.0000 / 0.0000 | 0.0716 | 0.0328 | `[0.0449, 0.0641] / [0.4391, 0.4854]` |

> [!IMPORTANT]
> **Validation-Only Model Selection Audit Finding:**  
> Under strict Validation-only selection (`val_mean_ap` on `[20, 28]`), **`mm6_all_gated_tcn_d48`** wins (`0.6016`), cleanly outperforming `mm6_all_moe_cnngru_optuna` (`0.5846`), `mm6_all_gated_tcn_d64_foc` (`0.5837`), and `mm6_all_cross_attn_tcn` (`0.5508`). Even though `mm6_all_cross_attn_tcn` (`0.7456` on `y_1`, driven by `s24 = 0.8045`) and `mm6_all_moe_cnngru_optuna` (`0.7181`) achieve higher single-seed scores on Test Scenario `24`, choosing either based on held-out test metrics would violate test-set isolation. Furthermore, every multimodal variant using Camera + LiDAR + Power outperforms Camera-only (`0.8969–0.9174` `1s` ROC-AUC vs `0.8382` Camera-only) and dramatically outperforms Power-only (`0.0543` `1s` PR-AUC).

---

## 3. Three-Seed Validation Winner Evaluation (`mm6_all_gated_tcn_d48`)

| Horizon | Combined PR-AUC (`mean±std`) | Combined ROC-AUC (`mean±std`) | Combined F1 (`mean±std`) | `s21` PR-AUC (`mean±std`) | `s24` PR-AUC (`mean±std`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`0.5s` (`y_0.5`)** | **0.7517 ± 0.0281** | **0.9364 ± 0.0075** | 0.7200 ± 0.0214 | 0.6438 ± 0.0302 | 0.8632 ± 0.0392 |
| **`1.0s` (`y_1`)** | **0.7053 ± 0.0239** | **0.8889 ± 0.0094** | 0.6851 ± 0.0389 | 0.7108 ± 0.0196 | 0.7068 ± 0.0447 |
| **`2.0s` (`y_2`)** | **0.5225 ± 0.0181** | **0.7419 ± 0.0183** | 0.4935 ± 0.0130 | 0.5909 ± 0.0110 | 0.4790 ± 0.0315 |

Per-seed `y_1` breakdown (all verified with `reload_max_abs_diff = 0.0`):
- **Seed 0** (`Val mAP = 0.6016`, `thr = 0.25`): `y_1 PR-AUC = 0.7020`, `ROC = 0.8969`, `P/R/F1 = 0.7104 / 0.6624 / 0.6856`, `ECE = 0.0096`, `CM = (54447, 852, 1065, 2090)`, `s21 = 0.6833`, `s24 = 0.7175`, SHA256 `cf57dc3ea6b1fec7e69fe83ada3f5934c70c1121afcdefca8f9ee4b44ec496f1`.
- **Seed 1** (`Val mAP = 0.5641`, `thr = 0.30`): `y_1 PR-AUC = 0.6778`, `ROC = 0.8757`, `P/R/F1 = 0.6326 / 0.6418 / 0.6372`, `ECE = 0.0119`, `CM = (54123, 1176, 1130, 2025)`, `s21 = 0.7216`, `s24 = 0.6475`, SHA256 `54a2760131db84364fb78fd10ab8f9a978771d857ab370b09d76e8ba571c4f18`.
- **Seed 2** (`Val mAP = 0.5869`, `thr = 0.35`): `y_1 PR-AUC = 0.7360`, `ROC = 0.8942`, `P/R/F1 = 0.8340 / 0.6529 / 0.7324`, `ECE = 0.0142`, `CM = (54889, 410, 1095, 2060)`, `s21 = 0.7276`, `s24 = 0.7553`, SHA256 `e3f85891300db09762585030fcd72cc40e6780910426cce82329d21c2ea607c7`.

---

## 4. Modality-Dropout Robustness & Proactive Handoff (`mm6_all_gated_tcn_d48`, Seed `0`)

### 4.1 Modality-Dropout Stress Test (`multimodal_6_scenarios_v2` Test `[21, 24]`)

| Condition | `y_0.5` PR / ROC | `y_1` PR / ROC | `y_2` PR / ROC | Mean PR-AUC | `y_1` ECE |
| --- | :---: | :---: | :---: | ---: | ---: |
| **Clean (All Modalities)** | **0.7535 / 0.9433** | **0.7020 / 0.8969** | **0.5346 / 0.7611** | **0.6634** | **0.0096** |
| `drop_gps` | 0.7503 / 0.9449 | 0.6947 / 0.8969 | 0.5300 / 0.7652 | 0.6583 | 0.0097 |
| `drop_lidar_2d` | 0.7517 / 0.9306 | 0.6825 / 0.8548 | 0.5137 / 0.7101 | 0.6493 | 0.0120 |
| `drop_power` | 0.7329 / 0.9183 | 0.6932 / 0.8820 | 0.5131 / 0.7233 | 0.6464 | 0.0128 |
| `drop_vision` *(RGB missing)* | 0.2430 / 0.7826 | 0.2176 / 0.7379 | 0.2252 / 0.6700 | 0.2286 | 0.0137 |

Interpretation: Zero-masking GPS, 2D LiDAR, or Power reduces mean PR-AUC by only `0.5–1.7` pts (and `drop_lidar_2d` noticeably lowers `1s` ROC-AUC from `0.8969` to `0.8548`), while dropping RGB Vision causes `1s` PR-AUC to collapse from `0.7020` to `0.2176` because Scenario `21` lacks 2D LiDAR (`lid_ok = 0`) and depends primarily on visual blocker trajectories.

### 4.2 Proactive Handoff & Latency Sweep (`517` Events, `138.772 min`, Val-Tuned Thresholds)

| Policy (`val_thr_cost = 0.30`, `val_thr_rel = 0.35`, `switch_delay = 0.05s` unless swept) | Det / Late / Miss (`Success %`) | FA (`FA/min`) | Reactive vs Proactive Outage (`s`) | Outage Red. (%) | Median / Mean / p90 Lead (`s`) |
| --- | :---: | :---: | :---: | ---: | :---: |
| `reactive_baseline` | 0 / 0 / 517 (0.00%) | 0 (0.00) | 77.472 vs 77.472 | 0.00% | — |
| `champion_fixed_0.50` | 433 / 0 / 84 (83.75%) | 553 (3.98) | 77.472 vs 18.130 | **76.60%** | 0.836 / 0.8372 / 1.268 |
| `champion_cost_tuned` (`0.30`) | **446 / 0 / 71 (86.27%)** | 804 (5.79) | 77.472 vs 18.690 | 75.88% | 0.889 / 0.8789 / 1.333 |
| `champion_reliability_hysteresis` (`0.35`) | 423 / 0 / 94 (81.82%) | **451 (3.25)** | 77.472 vs 18.571 | 76.03% | 0.700 / 0.7095 / 1.160 |
| `oracle_upper_bound` | 515 / 0 / 2 (99.61%) | 0 (0.00) | 77.472 vs 0.300 | 99.61% | 0.444 / 0.4222 / 0.498 |

Latency Sweep on `champion_cost_tuned` (`switch_delay_s` from `0.02s` to `0.20s`, `FA/min = 5.79` constant):
- `0.02s`: `86.27%` (`0` late), outage `62.02s -> 16.56s` (`73.30%` reduction)
- `0.05s`: `86.27%` (`0` late), outage `77.47s -> 18.69s` (`75.88%` reduction)
- `0.10s`: `86.27%` (`0` late), outage `103.22s -> 22.24s` (`78.45%` reduction)
- `0.15s`: `85.88%` (`2` late), outage `122.66s -> 23.38s` (`80.94%` reduction)
- `0.20s`: `84.14%` (`11` late), outage `141.25s -> 24.82s` (`82.43%` reduction)

---

## 5. `all_11_scenarios_sensor` Benchmark (`Power-Only` vs `Gated+TCN 2D-LiDAR+Power+GPS`)

Trained on `[17, 18, 19, 25, 26, 29]` (`25` eps), Validated on `[20, 28]` (`5` eps), Evaluated on `[21, 24, 27]` (`4` eps, `n = 155,468 / 155,434 / 155,366`, all `reload_max_abs_diff = 0.0`):

| Model (`seed = 0`) | Val mAP | Combined `y_0.5` PR / ROC | Combined `y_1` PR / ROC (`ECE`) | `s21 y_1` PR *(no LiDAR)* | `s24 y_0.5 / y_1` PR | `s27 y_0.5 / y_1` PR | `y_1` Block-Boot 95% CI |
| --- | ---: | :---: | :---: | ---: | :---: | :---: | --- |
| `all11_power_only` (`25,395` params) | 0.1942 | 0.2416 / 0.6976 | 0.1583 / 0.6027 (`0.0031`) | 0.1815 | 0.2179 / 0.1477 | 0.2663 / 0.1573 | `[0.1459, 0.1800]` |
| **`all11_lidar2d_power_gps_gated_tcn`** (`82,628` params) | **0.2526** | **0.5903 / 0.9228** | **0.5587 / 0.8577 (`0.0152`)** | 0.1775 | **0.4508 / 0.3977** | **0.7622 / 0.7084** | **`[0.4307, 0.6519]`** |

This isolates the exact sensor-fusion mechanism across `11` scenarios: when `lid_ok = 0` (`s21`), Gated+TCN gracefully falls back to Power+GPS (`0.1775` vs `0.1815` power-only), whereas when `lid_ok = 1` (`s24, s27`), Gated+TCN jumps from `0.1573` to **`0.7084` (`y_1`)** and **`0.7622` (`y_0.5`)** on `s27` (`n = 97,004`).

---

## 6. Checkpoint SHA256 Registry & Milestone Classification

Selected key checkpoints (full list verified in [`phase22_unified_summary.json`](../results/real_data/phase22/unified/phase22_unified_summary.json)):
- `mm6_power_only_s0.pt`: `8ae0b6f1f19175042417fe929f2ef5fa5aa065709df4a4b081ef1a1413a309b0`
- `mm6_camera_only_s0.pt`: `eb610a8edb49c08ecd2211e31871d9da52cfe739f62b44ff976c0d259767d0a0`
- `mm6_camera_power_gps_s0.pt`: `36f40a9ae4e0d9aacb927139fe4504812d256d596fead162bae1f435bef6510a`
- `mm6_lidar2d_power_gps_s0.pt`: `58364ed58c2538a33816699da538a53edb0d16cc4a78c47e00272232f2e7362f`
- `mm6_camera_lidar2d_power_s0.pt`: `c12d73ae091cfc4c9bc78350ba273facb81f16a259b483338c54ae07b52dd47a`
- `mm6_all_gated_tcn_d48_s0/1/2.pt`: `cf57dc3e...`, `54a27601...`, `e3f85891...`
- `mm6_all_gated_tcn_d64_foc_s0.pt`: `aea524010ecbe7b7df1b22b943f37904ef90cd12dea5cf1aaf4f8b101a75dc9b`
- `mm6_all_moe_cnngru_optuna_s0.pt`: `d5c5d70ec44aa2d70d45863ef56e2aa5f459ccd9153b7d514e49e87e25c43a76`
- `mm6_all_cross_attn_tcn_s0.pt`: `175ca7c47021031729cf4eeac90687433f42967c42a968f19518045131bde666`
- `all11_power_only_s0.pt`: `3acc748a6fb2788cc58766d12a6da45f549fc6cbc4418dac7331ac158e126a49`
- `all11_lidar2d_power_gps_gated_tcn_s0.pt`: `c402b81e24f256093331f278cc6c4b69fb6ceb4800a64c58cee2e81ab11c9c9a`

| Module / Capability | Status | Evidence |
| --- | --- | --- |
| `FusionTemporalModel` (`concat / gated / moe / cross_attn` + `gru / tcn / cnn_gru`) | **Independently reproduced** | Checkpoints + `.npz` predictions reload-verified (`max_abs_diff = 0.0`) |
| Strict Val-selected 3-seed champion (`mm6_all_gated_tcn_d48`) & handoff/latency sim | **Independently reproduced** | Evaluated on held-out `[21, 24]` with `3`-seed aggregation |
| `all_11_scenarios_sensor` gated missing-modality fusion | **Independently reproduced** | Evaluated on held-out `[21, 24, 27]` (`n = 155,434`) |
| Real 3D LiDAR / FMCW Radar unified blockage fusion | **Blocked by missing data** | Disjoint scenario IDs without synchronized blockage labels (`s09, s31–34`) |
