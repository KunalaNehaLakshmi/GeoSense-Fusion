# Master Dataset Audit — All 33 DeepSense 6G Raw ZIP Archives (`data/raw/`)

**Audit Date:** 2026-11-27  
**Machine-Readable Matrix:** [MODALITY_COVERAGE_MATRIX.csv](MODALITY_COVERAGE_MATRIX.csv)

---

## 1. Global Inventory Across All 33 Archives

| Dataset Family | Scenarios | Total Rows | Blockage Labels? | Aux Labels? | Modalities | Unit1 (BS/Cam/LiDAR) Motion | Unit2 (TX/UE) Motion | Sampling Rate | Supervised Blockage Usable? | Auxiliary / SSL Pretraining Usable? |
|---|---|---:|---|---|---|---|---|---|---|---|
| **Static Roadside + Scalar Power** | `16` | `9,827` | Yes (`0/1`) | — | RGB, Scalar 60GHz Power | Unknown (no GPS) | Unknown (no GPS) | No timestamps | Audited only (no horizon `dt`) | Auxiliary camera only |
| **Camera + 64-Beam Power + GPS (Blockage)** | `17, 18, 19, 20, 21` (`22` dup) | `434,254` unique (`+20,000` dup `s22`) | Yes (`0/1`) | — | RGB, 64-beam Power, GPS | `static (0.0 m)` | `static (0.0 m)` | `12.05 Hz` (`s17–19`), `5.88–6.02 Hz` (`s20–21`) | **Yes (`5` scenarios; `s22` excluded)** | No (kept strictly separate from test) |
| **Camera + 64-Beam Power + GPS + 2D Polar LiDAR (Blockage)** | `24, 25, 26, 27, 28, 29` | `462,373` | Yes (`0`, `>0`, `-1`) | — | RGB, 64-beam Power, GPS, 2D Polar LiDAR `.mat` (`460x2` raw, `216x2` SCR) | `static (0.0 m)` | `static (0.0 m)` | `9.01 Hz` (`0.111 s`) | **Yes (`6` scenarios)** | No |
| **Multimodal 3D LiDAR + 4-Ant Radar + Moving UE** | `31, 32, 33, 34` | `18,667` | **No** | `unit1_beam`, `unit1_max_pwr`, `unit2_loc` + speed/alt | RGB, 64-beam Power, GPS, **3D `.ply` LiDAR**, **4-Ant `(4,256,250)` `.npy` Radar** | `static (0.0 m)` | **moving (`54.5–85.1 m`)** | `10.66–10.91 Hz` | **No (no blockage labels)** | **Yes — 3D LiDAR & Radar supervised UE localization / beam pred + SSL** |
| **Radar + 2D LiDAR + Beam/GPS** | `9` | `5,964` | **No** | `unit1_beam_index`, `unit2_loc_cal` | RGB, 64-beam Power, GPS, 2D LiDAR `.mat`, **4-Ant `(4,256,128)` `.mat` Radar** | `static (0.0 m)` | **moving (`54.6 m`)** | `9.01 Hz` | **No** | **Yes — Radar & 2D LiDAR aux + SSL** |
| **2D LiDAR + Moving UE (No Radar/Blockage)** | `8` | `4,043` | **No** | `unit1_beam_index`, `unit2_loc_cal` | RGB, 64-beam Power, GPS, 2D LiDAR `.mat` | `static (0.0 m)` | **moving (`35.7 m`)** | `9.01 Hz` | **No** | **Yes — SSL pretraining** |
| **Drone GPS/Attitude + Beam** | `23` | `11,387` | **No** | `unit1_beam_index`, pitch/roll/alt/3D vel | RGB, 64-beam Power, GPS, Drone IMU/Kinematics | `static (0.0 m)` | **moving drone (`54.3 m`)** | `7.04 Hz` | **No** | **Yes — SSL / trajectory validation** |
| **Moving Vehicle + BBox + Beam** | `1–7`, `10–15` | `15,822` | **No** | `unit1_beam_index`, `unit1_bbox` (`s10–15`) | RGB, 64-beam Power, GPS (`s1–7,13–15`), BBoxes | `static (0.0 m)` where present | **moving (`42.7–94.5 m`)** | `5.0–8.0 Hz` (`s1–5,7`) / None (`s6,10–15`) | **No** | **Yes — SSL / auxiliary camera/power pretraining** |

---

## 2. Critical Calibration, Platform-Motion, and Labeling Findings Verified Directly

1. **Calibration Metadata Absence Across All 33 ZIPs:** Zero archives include camera intrinsic matrices (`K`), distortion coefficients (`d`), checkerboard images, or camera-to-LiDAR extrinsic transforms (`T_lidar_camera`). Matches containing `"cal"` in `s08`/`s09` are `unit2/GPS_data_calibrated/` text files, and PNGs in `s31`/`s34` are scenario map diagrams (`scen_31_zoom.png`, `scen_34_zoom.png`).
2. **Fixed Roadside Sensing Platform (`unit1` Static):** Across all GPS-equipped scenarios (`s01–09`, `s13–15`, `s17–29`, `s31–34`), `unit1` (`RGB / LiDAR / Radar`) has `0.0 m` GPS span. Platform SLAM on `unit1` is unnecessary; moving-target tracking (`unit2` in `s01–09, s23, s31–34`) is genuine **dynamic object tracking from a static base station**.
3. **Duplicate & Label Anomalies Confirmed:** `scenario22 == scenario21` (excluded), `s20` has `6,583` missing label files, `s27` has `347` `-1.0` invalid labels, `s29` CSV specifies `.npy` while ZIP has `.mat`, `s24–29` have `1,859` NaN power files and `>100 s` timestamp discontinuities inside `seq_index=1`.
4. **Sampling Rate Constraints:** Blockage scenarios sample at `5.88–12.05 Hz` (`0.083–0.170 s/frame`), making `0.5 s`, `1.0 s`, and `2.0 s` horizons scientifically valid, while `0.1 s` is invalid on `s20–s29`.
