# Phase 23 — Official Radar Dataset Validation, Alignment & Memory Report

**Ingestion Module:** [`src/geosense/data/radar_blockage.py`](../src/geosense/data/radar_blockage.py)  
**Test Fixtures:** [`tests/test_radar_blockage_pipeline.py`](../tests/test_radar_blockage_pipeline.py)  
**Statuses:** Archive Discovery **`Real data executed`** (`Missing` on disk) | Official Multi-Scenario & Single-CSV Validation **`Unit tested`** | Real Scenario 30 Data Loading **`Blocked by missing data`**

---

## 1. Local & Authenticated Archive Status Check

1. Checked `data\raw\`, `<local-data-drive>`, and `<user-downloads>` (`2026-11-29`): no `VABT.zip`, `Scenario30_v2.zip`, `scenario30.zip`, `Radar/radar_data.mat`, or `blockage_status.csv` is present locally (`data/raw/` holds the unchanged `33` ZIPs).
2. **`scripts/phase23_radar_blockage.py` Real-Data Gate Check:** Executed against `data\raw` and recorded cleanly in [`results/real_data/phase23/radar_blockage/radar_blockage_status.json`](../results/real_data/phase23/radar_blockage/radar_blockage_status.json):
   - `"status": "Blocked by missing data"` — awaiting authenticated user download from `https://www.deepsense6g.net/radar-aided-blockage-prediction/` (`Scenario30_v2.zip` / `VABT.zip`).
3. **Strict Non-Substitution Guard:** Verified [`data/raw/`](../data/raw) Scenarios `09` and `31–34` (`unit1_beam` / trajectory only) are never touched or mislabeled as Radar blockage datasets, and Scenarios `24–29` (`scenario24..29.zip`) contain `0` radar files.

---

## 2. Validated Official Formats & Alignment Rules (`Unit tested`)

| Schema Variant | Expected Directory / Files | Horizon Rule Verified | Validation & Rejection Invariants Tested |
|---|---|---|---|
| **Multi-Scenario VABT / Scenario 30 Series Format** | `<root>/<scenario>/Radar/radar_data.mat` (`4`-ant complex IQ or cell array) + `blockage_status.csv` (`x_1..x_8`, `blockage_1..blockage_10`) | **Direct official targets (NO double horizon shift):** `Future-1 = blockage_1`, `Future-5 = max(blockage_1..5)`, `Future-10 = max(blockage_1..10)`. Any `NaN`/`-1` inside `1..H` sets horizon `H` to `NaN`. | Enforces 1-based `1 <= x_i <= N_frames`, integer values, strict monotonicity `np.diff(x) > 0` (rejects duplicates / backwards indices), binary `{0, 1}` / `NaN` label validation, and per-scenario sample/rejection stats. |
| **Separate Raw Current-Frame Format** | `<root>/<scenario>/Radar/radar_data.mat` + `blockage_status.csv` (`blockage`) OR `scenario30_single_full.csv` (`unit1_radar_1`, `blockage_1`) | Applies `compute_causal_future_horizons(blocked, seq_ids, (1, 5, 10))` strictly **within** `(scenario_id, seq_index)`. Sequence tails lacking `H` future steps are `NaN`. | Enforces `len(iq_all) == len(df)`, `_validate_binary_or_nan()` rejects `-1` -> `NaN` before sliding future `max(b[t+1:t+1+H])` so `-1` propagates `NaN` across overlapping lookahead intervals rather than becoming `0`. |

Both formats were verified end-to-end inside [`tests/test_radar_blockage_pipeline.py`](../tests/test_radar_blockage_pipeline.py):
- `4`-scenario `VABT.zip` fixture (`scenario24..27`, `4`-antenna `(N, 4, 64, 32)` `.mat` + `x_1..x_8` + `blockage_1..blockage_10`): confirmed `4/4` scenario discovery, rejected injected out-of-range `x_8` (`1`), rejected duplicate `x_7 == x_8` (`1`), flagged `-1` in `blockage_2` (`1`), and asserted exact equality against `blockage_1..10`.
- Raw current-frame `blockage` fixture (`150` frames, injected `-1` at index `50`): confirmed index `45` (`Future-5`) and `40` (`Future-10`) both receive `NaN`.

---

## 3. Memory Estimation & RTX 4050 / 16 GB RAM Budget (`estimate_radar_memory_report`)

Verified pre-allocation byte budget for `(3, 64, 64)` Range-Doppler + CA-CFAR SNR + Angle-Doppler maps (`seq_len = 8`, `batch_size = 64`):

| Workload Scale | Eager `(M, 8, 3, 64, 64) f32` *(Old)* | Memmap Per-Frame Cache (`f16`) | Index Table `(M, 8) i64` | GPU Batch (`64` windows, `f32`) | RAM Compatibility (`16 GB` Host / `6 GB` VRAM) |
|---|---:|---:|---:|---:|---|
| **Scenario 30 (`14,666` frames, `14,600` windows)** | `5,475.0 MB` | **`343.734 MB`** | `0.891 MB` | `24.0 MB` | Fits easily (`< 3%` of RAM, `< 1%` VRAM) |
| **Multi-Scenario `50k` frames (`49,900` windows)** | `18,712.5 MB` *(OOM)* | **`1,171.875 MB`** | `3.046 MB` | `24.0 MB` | Safe (`~7.5%` virtual memmap, zero OOM) |
