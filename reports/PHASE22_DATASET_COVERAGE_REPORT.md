# Phase 22 — Complete Dataset Coverage Report (`33 / 33` Raw ZIP Archives)

**Audit Script:** [phase22_audit_coverage.py](../scripts/phase22_audit_coverage.py)  
**Machine-Readable Inventory:** [PHASE22_SCENARIO_MODALITY_MATRIX.csv](PHASE22_SCENARIO_MODALITY_MATRIX.csv)  
**Audit Output JSON:** [dataset_coverage_audit.json](../results/real_data/phase22/dataset_coverage_audit.json)  
**Milestone Status:** `Independently reproduced` *(programmatic audit of all 33 archives directly from `data/raw/*.zip`)*

---

## 1. Global Archive Inventory & Duplicate Verification

- **Archives Audited:** `33 / 33` ZIP files in `data/raw/` (`209.90 GB` total compressed).
- **Duplicate Proof (`s21 == s22`):** `scenario21.zip` (`3.604 GB`) and `scenario22.zip` (`3.603 GB`) both contain `20,000` rows with **byte-for-byte identical CSV SHA256** (`c3ef297312ca6859765ea2fb14b826ecb1fcc7eaa3e83f2046a9a8ea41d5b6d5`). `s22` is strictly excluded from parsing, training, validation, and testing (`split_role = DUPLICATE_EXCLUDED`).
- **Unique Dataset Totals:** `962,365` total unique CSV rows across `32` unique scenarios (`906,454` rows in `12` explicit blockage scenarios `s16–21, s24–29`; `55,911` rows in `20` non-blockage scenarios `s01–15, s23, s31–34`).
- **Calibration Asset Audit (`0 / 33`):** Zero archives contain camera intrinsic matrices (`K`), distortion vectors, checkerboard calibration images, or LiDAR–camera extrinsic transforms (`T_cam_lidar`). Keyword hits (`labelImg/.travis.yml` in `s06`, `unit2/GPS_data_calibrated/` in `s08–09`, `unit1/create_LIDAR_mat_data.py` in `s29`) are unrelated configuration/GPS/conversion files.

---

## 2. Synchronized Modality Counts, Anomalies & Data Hygiene

### A. Blockage-Labeled Scenarios (`s16–21, s24–29`, excluding duplicate `s22`)

| Scenario | CSV Rows | Sync Timestamps (`Hz`) | RGB / Power / GPS / 2D-LiDAR Valid Rows | Missing / Invalid Labels | Power NaN Files | Repaired `.npy -> .mat` | Contiguous Episodes (`Max Δt` Inside Ep) |
|---|---:|---:|---|---:|---:|---:|---|
| `s16` | `9,827` | `0` *(no timestamps)* | `9,825` / `9,821` / `0` / `0` | `0` / `0` | `6` | `0` | `150` eps *(unsuitable for time-horizon labels)* |
| `s17` | `70,000` | `70,000` (`12.05 Hz`) | `70,000` / `70,000` / `70,000` / `0` | `0` / `0` | `0` | `0` | `4` eps (`max dt = 0.333 s`) |
| `s18` | `120,000` | `120,000` (`12.05 Hz`) | `0` *(unextracted RGB)* / `120,000` / `120,000` / `0` | `0` / `0` | `0` | `0` | `6` eps (`max dt = 1.125 s`) |
| `s19` | `160,000` | `160,000` (`9.01 Hz`) | `0` *(unextracted RGB)* / `160,000` / `160,000` / `0` | `0` / `0` | `0` | `0` | `8` eps (`max dt = 1.000 s`) |
| `s20` | `64,254` | `64,254` (`6.02 Hz`) | `64,254` / `64,254` / `64,254` / `0` | **`6,583`** / `0` | `0` | `0` | `4` eps (`max dt = 2.000 s`) |
| `s21` | `20,000` | `20,000` (`5.00–5.88 Hz`) | `20,000` / `20,000` / `20,000` / `0` | `0` / `0` | `0` | `0` | `1` ep (`max dt = 1.250 s`) |
| `s24` | `40,000` | `40,000` (`9.01 Hz`) | `40,000` / `40,000` / `40,000` / `40,000` | `0` / `0` | `410` | `0` | `2` eps (`max dt = 0.500 s`) |
| `s25` | `78,549` | `78,549` (`9.01 Hz`) | `78,549` / `78,549` / `78,549` / `78,549` | `0` / `0` | `277` | `0` | `5` eps (`max dt = 1.000 s`) |
| `s26` | `80,000` | `80,000` (`9.01 Hz`) | `0` *(unextracted RGB)* / `80,000` / `80,000` / `80,000` | `0` / `0` | `359` | `0` | `1` ep (`max dt = 1.200 s`) |
| `s27` | `100,000` | `100,000` (`9.01 Hz`) | `0` *(unextracted RGB)* / `100,000` / `100,000` / `100,000` | `0` / **`347`** (`-1.0`) | `329` | `0` | `1` ep (`max dt = 0.148 s`) |
| `s28` | `63,824` | `63,824` (`9.01 Hz`) | `63,824` / `63,824` / `63,824` / `63,824` | `0` / `0` | `172` | `0` | `1` ep (`max dt = 0.200 s`) |
| `s29` | `100,000` | `100,000` (`9.01 Hz`) | `0` *(unextracted RGB)* / `100,000` / `100,000` / `100,000` | `0` / `0` | `312` | **`100,000`** | `1` ep (`max dt = 0.334 s`) |

> **Episode Continuity Verification:** Every processed episode in `data/processed/real_data/` strictly satisfies `max_episode_dt_gap_s <= 2.0 s` (`0.148–2.000 s`), ensuring zero cross-gap contamination inside sliding temporal windows (`T = 10`). Raw `>100 s` timestamp discontinuities in `s24` cleanly split `s24` into `2` contiguous episodes.

### B. Non-Blockage Auxiliary Scenarios (`s01–15, s23, s31–34`)

- **`s01–05, s07–08, s23`** (`27,273` rows total): `RGB + Power + GPS` (`+ 2D LiDAR` in `s08`); `unit1_beam_index` labels only, **`0` blockage labels**; audited only (not used for training).
- **`s06, s10–15`** (`3,957` rows; `s06=915, s10=524, s11=356, s12=648, s13=815, s14=512, s15=187`): Missing timestamps (`sync_ts = 0`), missing GPS in `s10–12`; audited only. (`s01–15 + s23 = 31,280` rows, `s09 = 5,964` rows, `s31–34 = 18,667` rows; total non-blockage = `55,911` rows.)
- **`s09`** (`5,964` rows, `9.01 Hz`): `RGB + Power + GPS + 2D LiDAR (.mat) + 4-Ant Radar (.mat, (4,256,128))`, **`0` blockage labels**; parsed & used strictly as Radar domain-transfer / CFAR-AoA verification set.
- **`s31–34`** (`18,667` rows, `10.66–10.91 Hz`): `RGB + Power + GPS + 3D LiDAR (.ply) + 4-Ant Radar (.npy, (4,256,250))`, **`0` blockage labels**; parsed (`s31–34`), cached (`8,153` contiguous frames across `116` sequences -> `s31=2000, s32=2000, s33=2000, s34=2000`, matching sequence-trimmed caps), and trained/evaluated strictly on auxiliary `8`-sector `unit1_beam` & `unit2` GPS range tasks.

---

## 3. Exact Scenario Consumption per Experimental Task *(Never Inflated by Audit Count)*

| Pipeline / Experiment | Train Scenarios | Validation Scenarios | Test Scenarios | Scenarios Explicitly Excluded / Unused & Why |
|---|---|---|---|---|
| **Camera-Only & Camera-Multimodal Blockage** | `[17, 25]` | `[20, 28]` | `[21, 24]` | `s22` (duplicate of `s21`); `s16` (no timestamps); `s18, s19, s26, s27, s29` (vision features unextracted — `560k` raw JPGs); `s01–15, 23, 31–34` (no blockage labels). |
| **Power-Only & All-11 Sensor Blockage** | `[17, 18, 19, 25, 26, 29]` | `[20, 28]` | `[21, 24, 27]` | `s22` (dup); `s16` (no timestamps -> cannot define `0.5/1.0/2.0 s` causal future horizons). |
| **2D LiDAR-Only Blockage (`BEV / Polar / Point2D`)** | `[25, 26, 29]` | `[28]` | `[24, 27]` | `s16–21` lack 2D LiDAR; `s08, s09` lack blockage labels; cached `15,000` frames/scenario (`90,000` BEV frames total). |
| **3D LiDAR Auxiliary (`Beam-8 / Localization`)** | Episode-split across `s31–34` (`train` eps); cross-scen `[31, 33]` | Episode-split val eps; cross-scen `[34]` | Episode-split test eps; cross-scen `[32]` | **Zero scenarios** have synchronized 3D LiDAR + blockage labels (`Blocked by missing data` for supervised blockage). |
| **Radar Auxiliary (`Range-Doppler / Angle-Doppler / Beam-8`)** | Episode-split across `s31–34`; cross-scen `[31, 33]` | Episode-split val eps; cross-scen `[34]` | Episode-split test eps (`+ s09` IQ signal verification) | **Zero scenarios** have synchronized Radar + blockage labels (`Blocked by missing data` for supervised blockage). |
