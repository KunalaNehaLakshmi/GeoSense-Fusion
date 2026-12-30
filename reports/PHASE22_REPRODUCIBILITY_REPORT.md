# GeoSense-Fusion Phase 22 — Reproducibility, Integrity & Execution Audit Report

**Status:** **Independently reproduced** (`76 / 76` pytest tests passing, `29 / 29` Phase 22 `.pt` checkpoints verified intact, `4 / 4` Phase 21 preserved checkpoints verified bit-exact, `12 / 12` notebooks executed with `0` cell errors)  
**Verification Script:** [`scripts/phase22_verify_reproducibility.py`](../scripts/phase22_verify_reproducibility.py)  
**Primary Machine Output:** [`results/real_data/phase22/reproducibility_verification.json`](../results/real_data/phase22/reproducibility_verification.json)  
**Notebook Status Log:** [`results/real_data/notebook_execution_status.json`](../results/real_data/notebook_execution_status.json)

---

## 1. Execution Hardware, Software Environment & Determinism

- **OS / Shell:** Windows (`.`), Virtualenv `.venv\Scripts\python.exe` (`Python 3.11.9`)
- **GPU Acceleration:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`CUDA available = True`)
- **Pinned Core Packages Checked Live:**
  - `torch = 2.11.0+cu128`
  - `optuna = 5.1.0`
  - `scikit-learn = 1.9.1`
  - `opencv-python = 5.1.0`
  - `scipy = 1.17.1`
  - `pandas = 3.1.1`
- **Determinism & Calibration Fixes Implemented in Phase 22:**
  - [`src/geosense/models/trainer.py`](../src/geosense/models/trainer.py): `fit()` now atomically persists both `best_model` (`best_state`) and validation-fitted Platt `calibration` inside `.pt` checkpoints (even on finished-run resume), and `load_checkpoint_into_model()` provides canonical reload verification.
  - All Phase 22 benchmark scripts seed Python/NumPy/PyTorch **before** model instantiation with `torch.backends.cudnn.deterministic = True`.
  - [`scripts/phase22_lidar2d.py`](../scripts/phase22_lidar2d.py): upgraded from direct `torch.save`/`np.savez_compressed` to buffered `io.BytesIO()` + `atomic_write_bytes()` after the initial reproducibility audit caught a corrupt zip stream (`KeyError: "filename 'storages' not found"`) on `lidar2d_polar_cnn_tcn_s0.pt`.

---

## 2. Automated Test Suite (`pytest`) Verification

Executed twice (`full suite` after all model scripts finished, and targeted `tests/test_phase22_upgrades.py` after the `phase22_lidar2d.py` atomic-save patch):
- `.\.venv\Scripts\python.exe -m pytest -q`: **`76 passed, 5 warnings in 68.08s`** (`0` failed, `0` skipped; `5` warnings are PyTorch JIT deprecation/tracer notices on `test_export_writes_artifacts`).
- `.\.venv\Scripts\python.exe -m pytest tests/test_phase22_upgrades.py -q`: **`3 passed in 7.36s`** (covers 2D Angle-Doppler beamforming, `PoseGraphSLAM` bundle-adjusted loop closure + ORB-SLAM3 availability gate, and trainer `best_model` + Platt calibration checkpoint roundtrip).

---

## 3. Preservation of Original Phase 21 Checkpoints (No Overwrites)

Verified bit-for-bit in `reproducibility_verification.json`:

| Artifact | Path | Verified SHA256 | Preserved Exact |
| --- | --- | --- | :---: |
| Exported Champion State | `results/real_data/advanced_research/champion_exported/model_state.pt` | `2c71fb005fdfcf0c480dc00201fd6675622c03a78781941de7c248158c366bdb` | **Yes** |
| Champion Seed 0 | `results/real_data/advanced_research/champion_s0.pt` | `ceb61fbf9fc9107613a07056235090bee3b66c179cacf9133c104a667bf22c50` | **Yes** |
| Champion Seed 1 | `results/real_data/advanced_research/champion_s1.pt` | `99094483e576886d857e07a90a915f8057517d236d4a163fe1ea105f28b1c988` | **Yes** |
| Champion Seed 2 | `results/real_data/advanced_research/champion_s2.pt` | `fba0bd3b332a67aeab4f061d7467af4f8cf33ce5556c303dda5704136da20a4f` | **Yes** |

---

## 4. Independent Checkpoint & Metric Re-Computation Audit (`29 / 29` Loaded)

Every `.pt` checkpoint generated across Phase 22 (`8` 2D LiDAR + `14` Unified Fusion [`12` unique `.pt` files] + `7` Auxiliary Beam8 Radar/3D LiDAR = `29` unique `.pt` files) was loaded cleanly with `torch.load(..., map_location='cpu', weights_only=False)` (`29/29 loaded, 0 errors`) and audited against saved `.npz` test predictions and summary JSONs:

### 4.1 Audit Catch & Atomic Repair (`lidar2d_polar_cnn_tcn_s0.pt`)
- **Initial `phase22_verify_reproducibility.py` finding:** `lidar2d_polar_cnn_tcn_s0.pt` (originally written with non-atomic `torch.save`) failed SHA256 verification (`9c516bc2... != 25df6d1e...`) and raised `KeyError: "filename 'storages' not found"` upon `torch.load()`.
- **Root-cause fix & verification:** Patched [`scripts/phase22_lidar2d.py`](../scripts/phase22_lidar2d.py) to serialize `.pt` and `.npz` via `io.BytesIO()` + `atomic_write_bytes()`, regenerated `lidar2d_polar_cnn_tcn_s0.pt` deterministically (`seed=0`), updated `phase22_lidar2d_summary.json` (new SHA256 `11208f32a108bdc765c49463701621dc04d2c264579640f7e86b5de19585dd5d`), and re-ran `phase22_verify_reproducibility.py`.

### 4.2 Recomputed Primary Benchmark Verification Table

| Suite / Checkpoint | SHA256 Match | Reported `y_1` PR-AUC | Recomputed `y_1` PR-AUC | Recomputed `y_1` ROC-AUC | Reload `max_abs_diff` |
| --- | :---: | ---: | ---: | ---: | ---: |
| `lidar2d_handcrafted_gru_s0` | `True` | 0.2128 | 0.2128 | 0.7113 | `0.0` |
| `lidar2d_polar_cnn_gru_s0` | `True` | 0.3691 | 0.3691 | 0.7458 | `0.0` |
| `lidar2d_bev_cnn_gru_s0` *(2D Champion)* | `True` | 0.7394 | 0.7394 | 0.9079 | `0.0` |
| `lidar2d_pointnet_gru_s0` | `True` | 0.3770 | 0.3770 | 0.8411 | `0.0` |
| `lidar2d_polar_cnn_tcn_s0` *(repaired)* | `True` | 0.3501 | 0.3501 | 0.7204 | `0.0` |
| `mm6_all_gated_tcn_d48_s0` *(MM6 Val Champion)* | `True` | 0.7020 | 0.7020 | 0.8969 | `0.0` |
| `mm6_all_gated_tcn_d48_s1` | `True` | 0.6778 | 0.6778 | 0.8757 | `0.0` |
| `mm6_all_gated_tcn_d48_s2` | `True` | 0.7360 | 0.7360 | 0.8942 | `0.0` |

*(Plus exact SHA256 match across all remaining Phase 22 checkpoints in `lidar2d`, `unified`, and `radar_lidar3d` Verified via `phase22_verify_reproducibility.py` & global SHA walk.)*

---

## 5. End-to-End Jupyter Notebook Verification (`12 / 12` Notebooks, Kernel: `geosense-fusion`)

Executed via `.\.venv\Scripts\python.exe scripts/execute_all_notebooks.py` -> outputs archived under `results/real_data/executed_notebooks/` and validated cell-by-cell inside `phase22_verify_reproducibility.py`:

| Notebook | Recorded Mode | Code Cells Exec | Errors | Real Data Valid? | Elapsed | Key Verified Output |
| --- | --- | :---: | :---: | :---: | ---: | --- |
| `00_environment.ipynb` | `Executed` | 2 / 2 | 0 | **Yes** | 15.22s | `OpenCV: 5.1.0`, `pandas: 3.1.1` |
| `01_dataset_audit.ipynb` | `Executed` | 3 / 3 | 0 | **Yes** | 81.36s | Saved `data/processed/dataset_inventory.csv` |
| `02_eda_labels.ipynb` | `Executed` | 2 / 2 | 0 | **Yes** | 12.09s | Label / episode figures rendered |
| `03_baselines.ipynb` | `Executed` | 2 / 2 | 0 | **Yes** | 9.73s | Real baseline `PR-AUC=0.5131, ROC=0.7949` |
| `04_detection_tracking.ipynb` | `Executed` | 2 / 2 | 0 | **Yes** | 11.27s | `50` cached detections reused cleanly |
| `05_camera_geometry.ipynb` | `Gated_Missing_Calibration` | 2 / 2 | 0 | **Gated** | 6.50s | Explicitly blocked on missing 3x3 homography |
| `06_3d_reconstruction.ipynb` | `Gated_Missing_Calibration` | 1 / 1 | 0 | **Gated** | 6.36s | Explicitly gated until calibration & clouds matched |
| `07_los_risk_features.ipynb` | `Executed` | 2 / 2 | 0 | **Yes** | 6.99s | Frame-warning verified (`1.044` units) |
| `08_temporal_fusion.ipynb` | `Executed` | 3 / 3 | 0 | **Yes** | 16.91s | `PR-AUC=0.5423, ROC=0.8457` |
| `09_evaluation_handoff.ipynb` | `Executed` | 1 / 1 | 0 | **Yes** | 8.74s | `mean_lead_time_s = 0.2986` |
| `10_final_results.ipynb` | `Executed` | 1 / 1 | 0 | **Yes** | 7.64s | Saved `results/master_metrics.csv` (`37x26`) |
| `11_end_to_end_synthetic.ipynb` | `Executed_Isolated_Synthetic` | 4 / 4 | 0 | **Isolated Synth** | 14.00s | Synthetic sanity pipeline (`not mixed with real`) |

---

## 6. Milestone Status (`8`-Category Classification)

| Verification Dimension | Status | Evidence |
| --- | --- | --- |
| Automated unit & upgrade tests (`pytest`) | **Unit tested** | `76 / 76` passed (`68.08s`); `3 / 3` Phase 22 upgrade tests passed (`7.36s`) |
| Phase 21 checkpoint & audit preservation | **Independently reproduced** | `4 / 4` Phase 21 SHA256 hashes exact |
| Phase 22 `.pt` + `.npz` metric & reload checks (`29` checkpoints) | **Independently reproduced** | `29 / 29` loaded, SHA256 exact, `reload_max_abs_diff = 0.0` |
| Real-data & gated notebook suite (`12` notebooks) | **Independently reproduced** | `9` real-data + `2` calibration-gated + `1` isolated synthetic (`0` cell errors) |
