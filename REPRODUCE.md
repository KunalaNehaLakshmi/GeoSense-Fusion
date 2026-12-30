# Reproducing GeoSense-Fusion Phase 26 Results (`REPRODUCE.md`)

> **Important Prerequisite:** Raw DeepSense6G archives, derived `.pkl`/`.npz` feature datasets, unapproved model checkpoints (`checkpoints/phase26/*.pt`), dataset-dependent normalization statistics (`norm_stats*.json`, `los_norm_stats.json`), and sample-level frame manifests (`detector_audit_sample_500.json`, `hand_labels_200.json`) are **not bundled** in this repository (kept local via `.gitignore`; see [`data/README.md`](data/README.md)). Embedded normalization keys (`los_norm_stats`, `norm_v2_summary`) were stripped from the publication copies of `phase2_3_4_results.json` and `phase24_diagnostics.json` without altering evaluation metrics. Pre-computed JSON/CSV summaries are preserved under `results/real_data/` and `reports/`. Note that `results/real_data/phase26/phase2_3_4/p4_champion_final_eval.json` was absent from both audited local workspaces and must be regenerated locally if raw data are configured.

## 1. Environment & Verification Tests

```powershell
# Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e . --no-deps

# Optional vision extra for YOLO detection extraction
pip install -r requirements-vision.txt

# Run regression, causality, geometry, trajectory & metric test suite
python -m pytest -q
```

*(On Linux/macOS: use `python3.11 -m venv .venv` and `source .venv/bin/activate`.)*

---

## 2. Prepare Local DeepSense6G Datasets

Configure paths in `configs/real_data.yaml`, place authorized DeepSense6G ZIPs in `data/raw/`, then run:

```powershell
python scripts/validate_and_index_real_data.py
python scripts/build_real_datasets.py
python scripts/engineer_and_select_features.py
python scripts/phase24_extract_power64.py
```

---

## 3. Phase 0 Audit & Baseline Reproduction

```powershell
python scripts/phase0_rescore_baselines.py
python scripts/phase0_2_label_audit.py
python scripts/phase0_3_error_analysis.py
python scripts/phase0_4_learning_curve.py
python scripts/phase0_5_detector_audit.py
python scripts/phase0_6_shortcut_audit.py
python -u scripts/phase26_p0_p1_audit.py
```

---

## 4. Phase 26 Training & Evaluation Pipeline

```powershell
# Extract yolov8s @ 416 detections (dev/test first; holdout [18,29] only post-freeze)
python -u scripts/phase26_extract_detections.py --scenarios 17 20 21 24 25 28
python -u scripts/phase26_extract_detections.py --include-holdout

# Phases 2-4: Tracker comparison (ds20/ds25/bt20), 7 trajectory models, T=10/27/45, 3-seed confirmation
python -u scripts/phase26_phase2_3_4_experiments.py

# Phase 4 Frozen Champion Evaluation on Val [20,28], Test [21,24] & MM6 Held-Out [18,29]
python -u scripts/phase26_eval_p4_winner_and_holdout.py

# Phase 5: End-to-End Pixel CNN comparison (EfficientNet-B0 & ResNet-18 crops)
python -u scripts/phase26_phase5_end2end_cnn.py

# Phases 6-8: Power-64 causal denoising, 2D-LiDAR corridor motion, 12-scenario eligibility & 4-fold Dev LOSO
python -u scripts/phase26_phase6_7_8.py

# Phases 9-12: Dwell sweep, loss/calibration, 7 modality subsets, 3-seed finalist, perturbations & [18,29]
python -u scripts/phase26_phase9_to_12_suite.py
```

---

## 5. Deliverable Compilation & Frontend Demo

```powershell
# Compile master CSVs under reports/
python scripts/phase26_build_deliverables.py

# Normalize any absolute paths in generated reports
python scripts/phase0_7_relativize_report_paths.py

# Standalone synthetic 3D digital twin frontend (Node.js 22.12+, no trained ML inference)
cd geosense-fusion-web
npm install
npm run build
npm run dev
```
