# DeepSense6G Radar-Only Future Blockage Prediction — Model & Verification Report

**Models Implemented In:** [`src/geosense/data/radar_blockage.py`](../src/geosense/data/radar_blockage.py) (reusing [`src/geosense/models/sensor_encoders.py`](../src/geosense/models/sensor_encoders.py) and [`src/geosense/models/temporal.py`](../src/geosense/models/temporal.py))  
**Runner Script:** [`scripts/phase23_radar_blockage.py`](../scripts/phase23_radar_blockage.py)  
**Unit Test Suite:** [`tests/test_radar_blockage_pipeline.py`](../tests/test_radar_blockage_pipeline.py) (`2 passed in 7.19s`)  
**Supervised Radar Blockage Status:** **`Unit tested`** / **`Blocked by missing data`** *(Real-data `Scenario30_v2.zip` / `VABT.zip` not present on disk and `/login`-gated; zero real-data blockage metrics fabricated)*

---

## 1. Architecture Suite (`Future-1`, `Future-5`, `Future-10` Multi-Horizon Output)

All three Radar-only sequence models consume causal windows of shape `(B, T=8, 3, 64, 64)` (Range-Doppler log-power, CA-CFAR SNR, Angle–Doppler map) and predict logits `(B, 3)` corresponding to **`Future-1`**, **`Future-5`**, and **`Future-10`** (~`0.11 s`, `0.55 s`, `1.10 s` at Scenario 30's `110 ms` cadence):

| Model Key | Spatial Frame Encoder (`(3, 64, 64)`) | Temporal Sequence Head | Verified Forward Output | Real-Data Training Status |
|---|---|---|---|---|
| **`radar_cnn_gru`** | `Radar2DCNNEncoder(3 -> 96)` (`Conv2d + BN + GELU + MaxPool` 3-stage) | `CNNGRUHead` (`cnngru` causal 1D conv + GRU) | `(4, 3)` finite, **Unit tested** | **`Blocked by missing data`** *(awaiting `Scenario30_v2.zip`)* |
| **`radar_cnn_tcn`** | `Radar2DCNNEncoder(3 -> 96)` (`Conv2d + BN + GELU + MaxPool` 3-stage) | `TCNHead` (dilated causal residual TCN) | `(4, 3)` finite, **Unit tested** | **`Blocked by missing data`** *(awaiting `Scenario30_v2.zip`)* |
| **`radar_transformer`** | `RadarTransformerEncoder(3 -> 96, patch=8, heads=4)` (2D spatial patches) | `TransformerTemporalHead` (`tf_enc`, causal triu mask) | `(4, 3)` finite, **Unit tested** | **`Blocked by missing data`** *(awaiting `Scenario30_v2.zip`)* |

---

## 2. Verification Results & Auxiliary Radar Evidence Kept Strictly Separate

1. **Automated Unit Tests (`pytest tests/test_radar_blockage_pipeline.py -q` -> `2 passed in 7.19s`):**
   - `test_causal_future_horizons_and_sequence_isolation`: Verified exact `Future-1` & `Future-2` lookahead targets and verified boundary `NaN` masking between separate sequences so future events never leak across episodes.
   - `test_vabt_mat_and_csv_loader_plus_three_models_forward`: Verified `Radar/radar_data.mat` + `blockage_status.csv` ingestion, `(8, 3, 64, 64)` tensor shapes, finite outputs, and forward passes for all 3 architectures on an isolated `tmp_path` test fixture.
2. **Runner Discovery Check (`.\.venv\Scripts\python.exe scripts/phase23_radar_blockage.py`):**
   - Returned cleanly with `"status": "Blocked by missing data"` and saved [`radar_blockage_status.json`](../results/real_data/phase23/radar_blockage/radar_blockage_status.json) without touching any Phase 21 or Phase 22 checkpoints.
3. **Strict Separation of Auxiliary Beam Results & Unsupervised Local Scenarios (`s09`, `s31–34`):**
   - Local radar archives (`s09` `5,964` `.mat` frames; `s31–34` `18,667` `.npy` frames) remain verified **real-data DSP executed** (`ca_cfar_2d` SNR `20.63–22.41 dB`, finite `angle_doppler_map`) and **evaluated on held-out auxiliary `8`-sector `unit1_beam`** (`Transformer` Top-2 `55.18%`, `Val = 31.81%`). They are **never** reported as blockage prediction results.
4. **Comparison Context (`Part B` Preserved 2D LiDAR Model):**
   - Meanwhile, our preserved Phase 22 **`lidar2d_bev_cnn_gru`** model already ran on real Scenarios `24–29` (`462,373` rows, `11,740` blocked labels) with `3`-seed **`y_0.5` (`~Future-5`) PR-AUC = `0.7477 ± 0.0239`**, **`y_1` (`~Future-9`) PR-AUC = `0.7397 ± 0.0229`** (`ROC-AUC = 0.9069 ± 0.0117`), `86.99%` event detection at `0.96 FA/min`, and `100%` SHA256 reproducibility.
