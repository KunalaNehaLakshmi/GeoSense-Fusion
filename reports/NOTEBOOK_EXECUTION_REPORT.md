# Notebook Execution Report (`00` through `11`)

**Execution Kernel:** `geosense-fusion` (`GeoSense-Fusion (Python 3.11)`, `.venv`)  
**Runner:** [execute_all_notebooks.py](../scripts/execute_all_notebooks.py) via `jupyter nbconvert --to notebook --execute`  
**Status JSON:** [notebook_execution_status.json](../results/real_data/notebook_execution_status.json)  
**Executed Copies:** [executed_notebooks](../results/real_data/executed_notebooks) (Originals preserved in [originals_backup](../notebooks/originals_backup))

---

## Summary Table

| Notebook | Execution Mode | Status | Duration (s) | Output / Artifact Produced |
|---|---|---|---:|---|
| `00_environment.ipynb` | Executed | **Passed** | `54.42` | Verified `.venv`, PyTorch CUDA RTX 4050, OpenCV, pandas |
| `01_dataset_audit.ipynb` | Executed | **Passed** | `90.55` | Audited `data/raw/` (`33` ZIPs) & `data/extracted/` |
| `02_eda_labels.ipynb` | Executed | **Passed** | `11.13` | EDA over `notebook_real_sample.csv` (`59,982` real rows) |
| `03_baselines.ipynb` | Executed | **Passed** | `27.30` | `PR-AUC=0.5131`, `ROC-AUC=0.7949` -> [notebook_baseline_metrics.json](../results/real_data/notebook_baseline_metrics.json) |
| `04_detection_tracking.ipynb` | Executed | **Passed** | `12.36` | GPU YOLOv8n `resumable_map` on `scenario21` frames |
| `05_camera_geometry.ipynb` | Gated (No Calib) | **Passed (Gated)** | `6.75` | `H = None` explicitly preserved + LOS unit check |
| `06_3d_reconstruction.ipynb` | Gated (No Calib) | **Passed (Gated)** | `6.49` | `T_lidar_camera = None, K_camera = None` explicitly preserved |
| `07_los_risk_features.ipynb` | Executed | **Passed** | `6.79` | Verified `point_to_segment_distance` geometry primitive |
| `08_temporal_fusion.ipynb` | Executed | **Passed** | `24.03` | `PR-AUC=0.5423`, `ROC-AUC=0.8457` -> [notebook_gru_metrics.json](../results/real_data/notebook_gru_metrics.json) |
| `09_evaluation_handoff.ipynb` | Executed | **Passed** | `8.94` | `outage_reduction_pct=65.74%` (`89` events) -> [notebook_handoff_metrics.json](../results/real_data/notebook_handoff_metrics.json) |
| `10_final_results.ipynb` | Executed | **Passed** | `8.27` | Aggregated `37` metric rows into [master_metrics.csv](../results/master_metrics.csv) (incl. `legacy_gru_y1`) |
| `11_end_to_end_synthetic.ipynb` | Executed (Isolated) | **Passed** | `15.80` | Verified isolated synthetic `v4.1.0` benchmark reference |

All **`12 / 12` notebooks** executed cleanly with return code `0`. Notebooks `05` and `06` remain honestly gated at missing homography/extrinsics (`None`) because DeepSense 6G raw ZIPs omit physical calibration files.
