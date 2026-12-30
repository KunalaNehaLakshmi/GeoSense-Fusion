# Phase 2: Raw Dataset Audit (`data/raw/`)

**Inspection Date:** 2026-11-27  
**Raw Directory:** `data\raw` (no top-level `raw/` directory; all 33 ZIP archives are in `data/raw/`)  
**Total Archive Size:** `209.90 GB` compressed (`~246 GB` uncompressed) across `33` ZIP files  
**Free Disk Space on `<local-data-drive>`:** `1,373.64 GB`

---

## 1. Executive Summary of Discovered Scenarios

The 33 archives belong to **DeepSense 6G** (Scenarios 1–29, 31–34; Scenario 30 is absent). Crucially, **only 13 archives contain explicit blockage labels (`unit1_blockage`)**, and **two of those (`scenario21.zip` and `scenario22.zip`) are duplicate copies of the exact same recording**:

| Group | Scenarios | Explicit Blockage Label (`unit1_blockage`) | Modalities Present | Rows | Notes / Anomalies |
|---|---|---|---|---:|---|
| **Blockage — Camera + Scalar Power** | `16` | Yes (`0.0` / `1.0`) | RGB (`.jpg`), scalar 60 GHz power (`.txt`), `seq_index` (150 seqs) | 9,827 | No GPS, no CSV timestamp column |
| **Blockage — Camera + 64-Beam Power + GPS** | `17, 18, 19, 20, 21, (22 dup)` | Yes (`0` / `1`) | RGB (`.jpg`), 64-beam 60 GHz power (`.txt`), `unit1_loc` & `unit2_loc` GPS, `time_stamp[UTC]`, `seq_index` | 454,254 (434,254 unique) | **`scenario21 == scenario22`** (identical CSV, 57,569/60,002 identical CRCs; only 2,433 `mmWave_power` CRCs differ); **`scenario20`** missing 6,583 `label_*.txt` files in `seq_index=4` |
| **Blockage — Camera + 64-Beam Power + 2D LiDAR + GPS** | `24, 25, 26, 27, 28, 29` | Yes (`0.0` clear, `>0` multi-digit blocker code, `-1.0` unknown) | RGB (`.jpg`), 64-beam 60 GHz power (`.txt`), 2D LiDAR `.mat` (`460x2` range/angle), `LiDAR_SCR` `.mat` (`216x2`), `unit1_loc` & `unit2_loc` GPS, `time_stamp[UTC]`, `seq_index=1` | 462,373 | **`scenario29.csv`** lists `.npy` for `unit1_lidar` while archive stores `.mat`; `seq_index=1` contains 102 s / 150 s timestamp gaps (`s24`, `s25`); some `mmWave_power` files contain `NaN`; **`LiDAR` is 2D polar `(range, angle)`, NOT 3D** |
| **Multi-Modal Beam/Sensing (No Blockage Label)** | `9`, `31, 32, 33, 34` | No (`unit1_beam_index` / `unit1_beam`) | RGB, 64-beam power, GPS (+ speed/alt in 31–34), 2D LiDAR `.mat` (`s9`) or 3D LiDAR `.ply` (`s31–34`), 4-antenna Radar `.mat` `(4,256,128)` (`s9`) or `.npy` `(4,256,250)` (`s31–34`) | 24,631 | Real Radar & 3D LiDAR exist here; no blockage labels |
| **Beam / BBox / Drone Scenarios (No Blockage Label)** | `1–8`, `10–15`, `23` | No (`unit1_beam_index`) | RGB, 60 GHz power, bbox/GPS (some also 2D LiDAR `.mat` in `s8`, drone kinematics in `s23`) | 27,209 | `Scenario3/resources/label/scenario3_label.csv` and `Scenario4/.../scenario4_label.csv` contain `unit1_beam_index`, not blockage |

---

## 2. Safety & Integrity Checks

* **Path Traversal Check:** All 33 ZIP archives returned `0` unsafe paths (`unsafe_paths == 0` across every entry in `reports/raw_dataset_inventory.csv`).
* **ZIP Integrity (`zf.testzip()`):**
  - Verified clean (`OK`) via full `testzip()` on all 16 archives `< 1.1 GB`: `Scenario1–5`, `scenario6_dev`, `scenario7_dev`, `scenario8`, `scenario10–16`, `scenario23_dev_w_resources`.
  - Large archives (`17–22`, `24–29`, `9`, `31–34`) are CRC32-verified member-by-member during streaming extraction via Python's `zipfile` (which verifies CRC32 on every read byte).

---

## 3. Critical Dataset Findings (Why Code Adaptation Is Essential)

1. **Duplicate Archive (`scenario21.zip` vs `scenario22.zip`):**
   - `scenario21.csv` and `scenario22.csv` (`20,000` rows each) are **byte-for-byte identical** (`df21.equals(df22) == True`), and all 20,000 `.jpg` frames, 20,000 `label_*.txt`, and GPS files have identical CRCs. Only `2,433` `mmWave_power_*.txt` files differ in CRC (first 80 bytes match).
   - **Action:** Exclude `scenario22` from all splits/training/evaluation to prevent 100% data leakage.
2. **Missing Labels in `scenario20.zip`:**
   - `scenario20.csv` has `64,254` rows, but `6,583` rows in `seq_index == 4` (`index >= 64255`) reference `unit1/label_data/label_64255.txt`..`label_70837.txt` which **do not exist** in the ZIP.
   - **Action:** Never infer missing labels; mark those rows invalid and exclude from supervised training/evaluation.
3. **CSV Path Bug in `scenario29.zip`:**
   - `scenario29.csv` specifies `./unit1/LiDAR_data/lidar_data_<k>.npy` in `unit1_lidar`, while the ZIP actually contains `unit1/LiDAR_data/lidar_data_<k>.mat` (from `unit1/create_LIDAR_mat_data.py`).
   - **Action:** Normalize `.npy` -> `.mat` lookup only when `.npy` is absent and `.mat` exists on disk, and record the resolution in validation reports.
4. **Multi-Digit Blockage Codes in Scenarios 24–29:**
   - `unit1_blockage` files contain `0.0` (clear), `-1.0` (unknown/invalid, e.g. in `scenario27`), or 3-digit positive codes (`321.0`, `351.0`, `382.0`, etc.). Sample inspection confirms `>0` corresponds to severe mmWave power drops and moving objects in `LiDAR_SCR_data`.
   - **Action:** Map `0.0 -> 0`, `> 0 -> 1` (while preserving raw code), and `< 0` / non-finite `-> NaN` (unknown).
5. **Timestamp Gaps Inside Single `seq_index` (Scenarios 24–29):**
   - Scenarios 24–29 have `seq_index == 1` for all rows, yet contain timestamp discontinuities up to `102.25 s` (`s24`) and `150.00 s` (`s25`).
   - **Action:** Split recordings into contiguous **sub-sequences / episodes** whenever `dt > 2.0 s` (or midnight wrap/negative gap) before computing `future_event_labels` or sliding windows!
6. **Radar & 3D LiDAR Availability:**
   - **No single scenario contains all four of `(RGB, 60GHz power, Radar/3D LiDAR, and explicit Blockage labels)` together.**
   - Radar (`.mat` complex IQ `(4,256,128)` in `s9`; `.npy` `(4,256,250)` in `s31–34`) and 3D `.ply` LiDAR (`s31–34`) appear only in non-blockage scenarios; Scenarios `24–29` have **2D polar LiDAR** `(460,2)` (`range_m`, `angle_rad`) alongside RGB, 64-beam power, GPS, and blockage labels.
   - **Action:** Train blockage prediction models on the real blockage scenarios (`16–21`, `24–29`) using their genuine available modalities (`power`, `rgb`, `gps`, `lidar_2d` where present) with explicit availability masks, and validate `sensors/radar.py` + `sensors/lidar.py` (`RadarEncoder`, `LiDARPointEncoder`, `range_doppler_map`, `cluster_points`) separately on real Radar/3D LiDAR samples from Scenarios 9 / 32 without fabricating blockage labels.

Full per-archive metadata is saved in `reports/raw_dataset_inventory.csv`.
