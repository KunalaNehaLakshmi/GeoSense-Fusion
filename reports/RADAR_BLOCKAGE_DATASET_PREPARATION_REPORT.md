# DeepSense6G Radar-Aided Blockage Prediction — Dataset Preparation & Acquisition Report

**Ingestion Module:** [`src/geosense/data/radar_blockage.py`](../src/geosense/data/radar_blockage.py)  
**Pipeline Script:** [`scripts/phase23_radar_blockage.py`](../scripts/phase23_radar_blockage.py)  
**Status Output:** [`results/real_data/phase23/radar_blockage/radar_blockage_status.json`](../results/real_data/phase23/radar_blockage/radar_blockage_status.json)  
**Current Dataset Status:** **`Blocked by missing data`** *(Pipeline **Implemented** and **Unit tested**; awaiting user-authenticated `Scenario30_v2.zip` / `VABT.zip`)*

---

## 1. Official Archive Discovery & Acquisition Gate

- **Local Discovery Result (`discover_radar_blockage_dataset`):** Checked `data\raw\`, `<local-data-drive>`, `<user-downloads>`, `<user-desktop>`, and `<user-documents>`. Confirmed **0 matches** for `VABT.zip`, `Scenario30_v2.zip`, `scenario30.zip`, `radar_data.mat`, or `blockage_status.csv`.
- **Official Source Verification:**
  - `https://www.deepsense6g.net/radar-aided-blockage-prediction/` (`"Download All Scenarios Dataset"`) points to `Scenario30_v2.zip` (prose refers to `VABT.zip` boilerplate + `Scenario 24–29` buttons which point to 2D-LiDAR `scenario24.zip..scenario29.zip` archives with `radar_hits = 0`).
  - `https://deepsense6g.net` requires **`/login` authentication** on all download buttons, and Chrome DevTools remote debugging (`DevToolsActivePort`) is unavailable locally. Per non-bypass policy, the pipeline stops cleanly rather than bypassing `/login` or substituting synthetic/beam-only data (`s09`, `s31–34`).

---

## 2. Implemented Dataset Preparation Pipeline (`src/geosense/data/radar_blockage.py`)

Built cleanly atop Phase 22's verified FMCW radar DSP ([`src/geosense/sensors/radar.py`](../src/geosense/sensors/radar.py)) to support **both** official DeepSense layouts identically once supplied:

1. **`VABT` / `Scenario30_v2` Extracted Directory Layout:**
   - Reads `Radar/radar_data.mat` (`_load_radar_mat_array`, supporting both dense complex tensors and MATLAB object cell arrays `(N, 4, 256, 128)`) and `blockage_status.csv` (`index`, `x_1..x_k`, `blockage_1..blockage_10` or `blockage`).
2. **`umut-demirhan/Radar-aided-blockage-prediction` Single-CSV Layout:**
   - Reads `scenario30_single_full.csv` (`unit1_radar_1` `.mat` paths + `blockage_1`), enforces strict `len(iq_all) == len(blocked)` alignment check.
3. **3-Channel Physical Radar Tensor Representation (`_radar_3ch_tensor -> (3, 64, 64)`):**
   - Channel 0: Log-power Range-Doppler (`range_doppler_cube` with Hann windowing & MTI zero-Doppler clutter subtraction).
   - Channel 1: 2D Cell-Averaging CFAR log-SNR map (`ca_cfar_2d`).
   - Channel 2: 2D Bartlett ULA **Angle–Doppler** spectrum (`angle_doppler_map`).
4. **Strictly Causal Horizon Construction (`compute_causal_future_horizons`) & Split Isolation:**
   - Constructs binary `Future-1`, `Future-5`, `Future-10` targets (`any(blockage[t+1 : t+1+H] == 1)`) strictly **within** contiguous `seq_index` episodes (marking sequence-tail frames `NaN` so targets never bleed across episode boundaries).
   - Splits sequences contiguously (`70% / 15% / 15%` by `seq_index` when multiple sequences exist, or chronological with a `10`-frame embargo gap when single-sequence) so adjacent windows never leak between train, validation, and test.

---

## 3. How to Run Real-Data Execution Once `Scenario30_v2.zip` Is Supplied

1. Sign in at `https://www.deepsense6g.net/radar-aided-blockage-prediction/` (or `/scenario-30/`) in a browser and place the downloaded archive (`Scenario30_v2.zip` or `VABT.zip`) in `data\raw\`.
2. Execute:
   ```powershell
   .\.venv\Scripts\python.exe scripts/phase23_radar_blockage.py
   ```
3. Outputs (`Radar CNN`, `Radar TCN`, `Radar Transformer` checkpoints + SHA256s + `Future-1/5/10` PR-AUC, ROC-AUC, F1) will automatically be written to `results/real_data/phase23/radar_blockage/`.
