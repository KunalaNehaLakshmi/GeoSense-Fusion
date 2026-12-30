# Phase 8: Notebook Execution Plan

## Execution Order (Dependency Graph)

1. `00_environment.ipynb` — Verify `.venv` (`geosense-fusion` kernel, Python 3.11.9, PyTorch `2.11.0+cu128`, CUDA RTX 4050, OpenCV, pandas).
2. `01_dataset_audit.ipynb` — Inventory raw ZIP archives (`data/raw/`) and extracted scenario directories (`data/extracted/`).
3. `02_eda_labels.ipynb` — Real-data EDA on parsed DeepSense6G timestamps and future blockage labels (`y_0.5`, `y_1`, `y_2`) across real episodes.
4. `03_baselines.ipynb` — Leakage-aware baseline (`logistic_baseline`) on real DeepSense6G multimodal features (`y_1`).
5. `04_detection_tracking.ipynb` — GPU YOLOv8n `resumable_map` inference on real extracted frames (`data/extracted/scenario21/unit1/camera_data`, bounded sample for notebook execution).
6. `05_camera_geometry.ipynb` — Geometry primitive sanity check (`H = None` explicitly preserved because DeepSense6G archives do not ship surveyed ground-plane homography matrices).
7. `06_3d_reconstruction.ipynb` — Projection branch check (`T_lidar_camera = None, K_camera = None` explicitly preserved because real extrinsics/intrinsics are absent in raw archives).
8. `07_los_risk_features.ipynb` — LOS segment geometry unit check.
9. `08_temporal_fusion.ipynb` — Real-data grouped sequence windowing (`episode_id`) and GPU `train_gru_classifier` training on `y_1`.
10. `09_evaluation_handoff.ipynb` — Real-data evaluation (`binary_metrics`) and proactive handoff simulation (`simulate_handoff`).
11. `10_final_results.ipynb` — Aggregate saved `results/*metrics*.json` into `results/master_metrics.csv`.
12. `11_end_to_end_synthetic.ipynb` — Isolated synthetic-only pipeline reference check (explicitly kept separate from real-data results).

## Backup & Output Policy
* Original unmodified notebooks are preserved in `notebooks/originals_backup/`.
* All notebooks are executed from a clean `geosense-fusion` kernel via `jupyter nbconvert --to notebook --execute`, with executed copies saved in `results/real_data/executed_notebooks/`.
