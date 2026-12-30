# DeepSense6G Official Blockage Dataset Re-Audit (`VABT.zip`, `Scenario 30`, `24–29`, `31–34`)

**Related Matrices:** [`DEEPSENSE_RADAR_BLOCKAGE_SCENARIO_MATRIX.csv`](DEEPSENSE_RADAR_BLOCKAGE_SCENARIO_MATRIX.csv) | [`UPDATED_MODALITY_COVERAGE_MATRIX.csv`](UPDATED_MODALITY_COVERAGE_MATRIX.csv)  
**Sibling Reports:** [`RADAR_BLOCKAGE_DATASET_PREPARATION_REPORT.md`](RADAR_BLOCKAGE_DATASET_PREPARATION_REPORT.md) | [`RADAR_BLOCKAGE_MODEL_REPORT.md`](RADAR_BLOCKAGE_MODEL_REPORT.md)

---

## 1. Executive Summary of Corrections to Previous Audit

The previous Phase 22 audit inspected the `33` ZIP archives present in `data\raw\` and correctly reported that none of those `33` archives contained synchronized Radar IQ + `unit1_blockage` labels. **However, checking official DeepSense6G documentation shows that the broader conclusion *"DeepSense6G has no Radar blockage labels"* was incomplete:**

1. **Missing Official Task-Specific Radar Blockage Dataset:** DeepSense6G officially publishes a **Radar-Aided Blockage Prediction** dataset (`Scenario 30` / `Scenario30_v2.zip`, documented with `14,666` samples at `~9.09 Hz` / `110 ms` cadence, `Radar/radar_data.mat`, and `blockage_status.csv` binary labels `0/1` over `future-1`, `future-5`, `future-10`), alongside companion code ([`umut-demirhan/Radar-aided-blockage-prediction`](https://github.com/umut-demirhan/Radar-aided-blockage-prediction)).
2. **Local Computer & `33`-ZIP Inclusion Check:** Searching `data\raw\`, `<local-data-drive>`, `<user-downloads>`, `Desktop`, and `Documents` confirmed **`VABT.zip`, `Scenario30_v2.zip`, `scenario30.zip`, `LiDAR.zip`, `radar_data.mat`, and `blockage_status.csv` are NOT present anywhere on disk**, and were **not** inside the previous `33`-archive audit.
3. **Why Automatic Download Is Blocked (`Authentication Gate`):** On `https://www.deepsense6g.net/radar-aided-blockage-prediction/`, `/lidar-aided-blockage-prediction/`, and `/scenario-30/`, every download button runs a site login guard (`if (!authenticated) redirect("/login")`), and the Chrome DevTools automation browser could not connect (`DevToolsActivePort` missing). Per non-bypass policy, we do **not** bypass the site's `/login` gate; real-data training/evaluation on `Scenario 30` therefore remains **`Blocked by missing data`** until the signed-in archive is placed in `data\raw\`.

---

## 2. Forensic Audit of `deepsense6g.net/radar-aided-blockage-prediction/` (`VABT.zip` vs `Scenario 30`)

Direct inspection of the official `deepsense6g.net` production frontend (`index-D9i131kE.js`, component `bce()`) and the companion GitHub repo clarifies an important discrepancy on the DeepSense website itself:

| Official Page Element | Stated on Page Prose | Actual Hardcoded Frontend Link / Repo Schema | Local `data/raw/` Audit Finding |
|---|---|---|---|
| **Page Title & Prose** | Scenarios **`[24 – 29]`**; *"Extract the `VABT.zip` file"* -> `Radar/radar_data.mat` + `blockage_status.csv` | Copy-pasted `"Step 2. Extract the VABT.zip file"` boilerplate (identical string also appears on `lidar-aided-blockage-prediction` and `lidar-aided-beam-prediction`) | **`VABT.zip` does NOT exist locally** |
| **Individual Buttons `Scenario 24..29`** | Scenarios `24–29` | Links directly to **`scenario24.zip .. scenario29.zip`** | All `6` already exist in `data/raw/`; inspection confirms `unit1/LiDAR_SCR_data/*.mat` and **`0` radar files** |
| **`"Download All Scenarios Dataset"` Button** | Labeled for radar-aided blockage development set | Links to **`Scenario30_v2.zip`** (Dropbox, gated behind `/login`) | **Missing from local disk (`Blocked by missing data`)** |
| **ML Challenge & Companion Repo** | *"Single real-world scenario"*; `future-1`, `future-5`, `future-10`; `Radar/radar_data.mat` + hidden challenge labels | [`scenario30_radar_blockage-prediction_inference.py`](https://github.com/umut-demirhan/Radar-aided-blockage-prediction) explicitly loads **`Scenario 30`** (`110 ms` interval, `blockage_1..10`) | Challenge test labels withheld by design; dev archive requires `/login` |

**Scenario 30 Separate Audit:** Official scenario catalog (`{id: 30, samples: 14666, modality: "Vision, mmWave Communication, LiDAR, Radar, Ground-Truth Blockage Label"}`) confirms Scenario 30 uses DeepSense Testbed 3 (`77 GHz` FMCW radar `4 x 256 x 128` @ `10 FPS`, `6–12 Hz` average `9 Hz`), paired with manually verified power-thresholded blockage labels in its **development dataset**, while its **ML Challenge test set** intentionally omits ground-truth blockage labels for leaderboard submission (`submission@DeepSense6G.net`). Neither `Scenario30_v2.zip` nor `scenario30.zip` is on disk locally.

---

## 3. Part B — `lidar-aided-blockage-prediction` Audit (`Scenarios 24–29`)

Direct inspection of `data/raw/scenario24.zip .. scenario29.zip` confirms these `6` ZIPs match the individual scenario downloads linked on `https://www.deepsense6g.net/lidar-aided-blockage-prediction/` (`462,373` total rows at `dt = 0.111 s` / `9.01 Hz`):

| Scenario | ZIP (`data/raw/`) | Total Rows | Valid `0` (LoS) | Blocked `1` (`%`) | Invalid (`-1.0`) | LiDAR Schema Locally |
|---:|---|---:|---:|---:|---:|---|
| **24** | `scenario24.zip` | 40,000 | 39,279 | 721 (`1.802%`) | 0 | `unit1/LiDAR_data/*.mat` & `LiDAR_SCR_data/*.mat` `(216, 2)` |
| **25** | `scenario25.zip` | 78,549 | 76,387 | 2,162 (`2.752%`) | 0 | `unit1/LiDAR_data/*.mat` & `LiDAR_SCR_data/*.mat` `(216, 2)` |
| **26** | `scenario26.zip` | 80,000 | 77,624 | 2,376 (`2.970%`) | 0 | `unit1/LiDAR_data/*.mat` & `LiDAR_SCR_data/*.mat` `(216, 2)` |
| **27** | `scenario27.zip` | 100,000 | 97,034 | 2,619 (`2.619%`) | 347 | `unit1/LiDAR_data/*.mat` & `LiDAR_SCR_data/*.mat` `(216, 2)` |
| **28** | `scenario28.zip` | 63,824 | 62,156 | 1,668 (`2.613%`) | 0 | `unit1/LiDAR_data/*.mat` & `LiDAR_SCR_data/*.mat` `(216, 2)` |
| **29** | `scenario29.zip` | 100,000 | 97,806 | 2,194 (`2.194%`) | 0 | `.npy` -> repaired `.mat` & `LiDAR_SCR_data/*.mat` `(216, 2)` |

*(Note: Official `lidar-aided-blockage-prediction`'s bundled `"All Scenarios"` `LiDAR.zip` containing `blockage_status.csv` pre-packaged splits (`blockage_1, blockage_5, blockage_10`) is also `/login`-gated, whereas the underlying `unit1_blockage` labels (`unit1/label_data/*.txt`) and `LiDAR_SCR_data/*.mat` for ALL 6 scenarios `24–29` are present locally and already evaluated cleanly by our **preserved Phase 22 `lidar2d_bev_cnn_gru`** model: `[25,26,29]` train / `[28]` val / `[24,27]` test -> `3`-seed `0.5s PR-AUC = 0.7477 ± 0.0239` [`≈ Future-5` at `9 Hz`], `1s PR-AUC = 0.7397 ± 0.0229` [`≈ Future-9`], `ROC-AUC = 0.9069 ± 0.0117`, `86.99%` event detection at `0.96 FA/min`, checkpoints untouched.)*

---

## 4. Part C — Empirical Investigation of Blockage Derivability on `Scenarios 31–34`

Inspecting all `18,667` rows across `scenario31_new.zip` (`7,012`), `scenario32.zip` (`3,235`), `scenario33.zip` (`3,981`), and `scenario34_new.zip` (`4,439`) in [`audit_s31_34_labels.py`](../results/real_data/phase22/s31_34_blockage_label_audit.json) and [`audit_partB_and_C.py`](../results/real_data/phase22/s31_34_power_residual_audit.json) proves:

1. **Columns Actually Present vs Absent:** CSVs contain `index, unit1_rgb, unit1_pwr_60ghz, unit1_lidar, unit1_radar, unit1_loc, unit2_loc, unit1_beam, unit1_max_pwr, time_stamp, seq_index, unit2_spd_over_grnd_kmph, ...` — **`0` blockage label columns** AND **no `unit2_direction` column** in `s31–34`.
2. **Why Valid Blockage Labels Cannot Be Reliably Derived from Power/GPS Alone (Mobile V2I Confounders):**
   - Unlike fixed `10.6 m` cross-street setups (`s24–30`), `Unit 2` is a **moving car** spanning `9.74–98.78 m` (`corr(log10 P, log10 d) = -0.2057 to -0.5422`), driving a `-2.70 to -4.71 dB/decade` range decay and clipping `unit1_max_pwr` near the receiver noise floor (`~0.14–0.15`; `p10 = 0.1476` in `s31`, `0.1526` in `s32`).
   - Testing transient step drops `<= -5 dB` vs the prior 5-frame causal median inside each sequence yields only **`1` (`s31`), `4` (`s32`), `4` (`s33`), `3` (`s34`) = `12 / 18,667` frames (`0.064%`)**, while a gentler `<= -3 dB` threshold fires **`226` times (`43, 25, 107, 51`)** across residual noise (`std = 1.25–1.98 dB`), GPS interpolation (`6.27%–9.27%` = `1,436` rows), TX antenna heading changes, and beam switches (`61–64` beams used), including `s33–34` night-time clips where manual RGB inspection is degraded.
   - **Scientific Verdict:** Any heuristic pseudo-label generated solely from power dips or uncalibrated `3D LiDAR` LOS corridors in `s31–34` would conflate range/noise-floor/beam-pattern fades with physical LOS blockage. Therefore, **no fabricated blockage labels or supervised blockage metrics are claimed on `s31–34`** (`Blocked by missing data`; auxiliary `8`-sector `unit1_beam` models remain strictly separated).
