# Running GeoSense-Fusion on Real DeepSense6G Data

> **Updated Note:** The GeoSense-Fusion real-data pipeline has been executed on `12` unique blockage-labelled DeepSense6G scenarios (`s16–s21, s24–s29`) plus auxiliary scenarios (`s9, s31–s34`). Raw DeepSense6G archives and derived `.pkl`/`.npz` caches are **not bundled** in this repository.

1. **Register and download** authorized scenario archives (`scenario16.zip`–`scenario29.zip`, excluding duplicate `scenario22.zip`) from <https://www.deepsense6g.net/> and place them in `data/raw/`.
2. **Validate and index**: run `python scripts/validate_and_index_real_data.py` (produces `reports/sample_index.csv` locally).
3. **Build processed episodes and splits**: run `python scripts/build_real_datasets.py` followed by `python scripts/engineer_and_select_features.py`.
4. **Extract specialized caches**: run `python scripts/phase24_extract_power64.py` and `python scripts/phase26_extract_detections.py --scenarios 17 20 21 24 25 28` (add `--include-holdout` only post-freeze).
5. **Image-space LOS priors**: `0 / 33` local DeepSense6G archives contain camera intrinsics `K` or `T_cam_lidar`. Corridor geometry uses Train/Val-derived normalized 2D image-space priors configured in `configs/link_annotations.yaml`.
6. **Split discipline**: always split by scenario and contiguous episode (`max_dt <= 2.0 s`), never by random frame. Tune thresholds and Platt calibration exclusively on validation scenarios.
7. See [`../data/README.md`](../data/README.md) and [`../REPRODUCE.md`](../REPRODUCE.md) for schemas, split manifests, and Phase 26 execution commands.
