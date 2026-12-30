# Phase 22 — Radar Blockage & Auxiliary Processing Report

**Signal Processing Module:** [radar.py](../src/geosense/sensors/radar.py) | **Architectures:** [sensor_encoders.py](../src/geosense/models/sensor_encoders.py)  
**Benchmark Script:** [phase22_radar_lidar3d_audit.py](../scripts/phase22_radar_lidar3d_audit.py) | **Summary JSON:** [phase22_radar_lidar3d_summary.json](../results/real_data/phase22/radar_lidar3d/phase22_radar_lidar3d_summary.json)

---

## 1. Component Milestone Matrix

| Component | Phase 22 Milestone Status | Scope & Dataset Reality |
|---|---|---|
| Multi-antenna FMCW Range-Doppler cube + MTI clutter suppression (`range_doppler_cube`) | `Unit tested` / `Real-data executed` | Verified on `s09` (`(4,256,128)` `.mat`) & `s31–34` (`(4,256,250)` `.npy`) |
| 2D CA-CFAR detector & physical radar feature extraction (`ca_cfar_2d`, `extract_radar_features_and_map`) | `Unit tested` / `Real-data executed` | Mean `18.9–19.15` CFAR peaks/frame, `20.63–22.41 dB` peak SNR |
| **NEW Phase 22:** 2D Angle–Doppler spectrum representation (`angle_doppler_map`) | `Unit tested` / `Real-data executed` | Bartlett ULA `(64, N_chirps)` across all 4 RX channels; verified finite on `s09` & `s32` |
| Temporal Radar models (`CNN+GRU`, `CNN+TCN`, `Transformer` on `8`-sector `unit1_beam`) | `Evaluated on held-out data` *(Auxiliary Task Only)* | Episode-grouped `s31–34` (`N_tr=4,963, N_va=1,295, N_te=1,573`), checkpoints + predictions saved |
| **Supervised Radar Blockage Prediction (`Scenario 30` / `s09` / `s31–34`)** | **`Unit tested` / `Blocked by missing data`** | **Correction (Re-Audit):** DeepSense6G officially hosts a labeled Radar blockage dataset (`Scenario 30` / `Scenario30_v2.zip`, referenced on `radar-aided-blockage-prediction`), which is **not** inside our `33` ZIPs in `data/raw/` and is `/login`-gated (`s09, s31–34` locally have `0` blockage labels). See [DEEPSENSE_OFFICIAL_DATASET_REAUDIT.md](DEEPSENSE_OFFICIAL_DATASET_REAUDIT.md). |

---

## 2. Raw Dataset Synchronization Audit for Radar IQ

Direct inspection across all `33` DeepSense archives confirms Radar IQ exists **only** in:
- **`s09`** (`5,964` rows, `9.01 Hz`, `(4, 256, 128) complex64` `.mat`): labeled with `unit1_beam_index` and `unit2_loc_cal` only (**zero blockage labels**).
- **`s31–34`** (`18,667` rows, `10.66–10.91 Hz`, `(4, 256, 250) complex64` `.npy`): labeled with `unit1_beam`, `unit1_max_pwr`, and `unit2_loc` only (**zero blockage labels**).

Because zero radar datasets ship `unit1_blockage`, **no radar blockage result is claimed or fabricated**.

---

## 3. Multi-Antenna IQ Processing (`Range-Doppler` + `Angle-Doppler` + `CFAR` + `AoA`)

Direct execution of upgraded [src/geosense/sensors/radar.py](../src/geosense/sensors/radar.py) on real raw archives (`20` samples each):
- **`s09` (`.mat`, `(4, 256, 128)`):** Mean `18.90` CA-CFAR detections/frame, mean peak SNR **`22.41 dB`**, `angle_doppler_map` shape `(64, 128)`, std `0.0669`, `100%` finite.
- **`s32` (`.npy`, `(4, 256, 250)`):** Mean `19.15` CA-CFAR detections/frame, mean peak SNR **`20.63 dB`**, `angle_doppler_map` shape `(64, 250)`, std `0.0005`, `100%` finite.

---

## 4. Auxiliary Task Only: Episode-Grouped Radar `CNN / TCN / Transformer` (`8`-Sector `unit1_beam`)

Trained deterministically (`seed=42`) on disjoint contiguous episodes within `s31–34` (`N_train=4,963`, `N_val=1,295`, `N_test=1,573`, strictly auxiliary `unit1_beam` sector target — **NOT blockage**):

| Model | Params | Val Acc | Test Top-1 | Test Top-2 | Bal. Acc | `s31` / `s32` / `s33` / `s34` Top-1 | Checkpoint SHA256 |
|---|---:|---:|---:|---:|---:|---|---|
| `radar_cnn_gru_beam8_ep` | `81,832` | `0.2757` | `0.1685` | `0.2931` | `0.1250` | `0.2650 / 0.0463 / 0.0539 / 0.4664` | `663095cf...` |
| `radar_cnn_tcn_beam8_ep` | `135,912` | `0.2857` | **`0.3859`** | `0.4774` | `0.1625` | `0.1767 / 0.5485 / 0.5279 / 0.0989` | `7f9f8129...` |
| **`radar_transformer_tf_beam8_ep`** | `151,112` | **`0.3181`** | `0.3668` | **`0.5518`** | **`0.1883`** | `0.3312 / 0.4978 / 0.2524 / 0.4064` | `6fa7737d...` |

- Notice `radar_transformer_tf_beam8_ep` achieves the highest validation accuracy (`31.81%`), highest balanced test accuracy (`18.83%` vs `12.50%` collapsed GRU), and highest Top-2 sector accuracy (`55.18%`, `2.2×` uniform chance over 2 sectors), demonstrating temporal attention/TCN extract genuine angular motion signatures across multi-vehicle scenes while multi-class minority sectors remain challenging (`16–19%` balanced accuracy).
