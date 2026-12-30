# GeoSense-Fusion: Geometry-Aware Multimodal AI for Proactive mmWave Blockage Prediction

GeoSense-Fusion is a multimodal computer-vision and machine-learning research codebase for proactive millimeter-wave (mmWave) line-of-sight (LOS) blockage prediction on **DeepSense6G** at horizons of `0.5 s`, `1.0 s`, and `2.0 s`, paired with a separate deterministic React + Three.js 3D digital twin demonstration.

- **Repository:** `https://github.com/KunalaNehaLakshmi/GeoSense-Fusion`
- **GitHub Owner:** `KunalaNehaLakshmi`
- **Package Version:** `0.4.1` (Phase 26 research pipeline)

> **Scope Boundary:** Trained PyTorch models run offline in Python on DeepSense6G-derived features. The `geosense-fusion-web/` frontend is a standalone **deterministic synthetic kinematic demonstration** with **no live ML model inference**. Wireless outage-reduction percentages are **discrete event-level simulations**, not live 5G mmWave RF hardware measurements.

---

## Table of Contents

- [Project Overview & Problem Statement](#project-overview--problem-statement)
- [Key Contributions](#key-contributions)
- [System Architecture](#system-architecture)
- [End-to-End Processing Pipeline](#end-to-end-processing-pipeline)
- [Dataset & Feature Engineering](#dataset--feature-engineering)
- [Detection & Tracking](#detection--tracking)
- [Geometry-Aware Trajectory Prediction](#geometry-aware-trajectory-prediction)
- [Multimodal Fusion & Temporal Models](#multimodal-fusion--temporal-models)
- [Evaluation Methodology & Verified Results](#evaluation-methodology--verified-results)
- [Digital Twin Demonstration](#digital-twin-demonstration)
- [Repository Structure](#repository-structure)
- [Installation & Execution Instructions](#installation--execution-instructions)
- [Reproducibility](#reproducibility)
- [Limitations & Future Work](#limitations--future-work)
- [Team Members](#team-members)
- [References & Dataset Acknowledgement](#references--dataset-acknowledgement)

---

## Project Overview & Problem Statement

Directional mmWave wireless links (`28–60 GHz`) depend heavily on unobstructed line-of-sight (LOS) propagation. Passing vehicles and pedestrians can cause abrupt received-power drops before a reactive radio controller can steer beams or switch to an alternate relay.

On real DeepSense6G streams, received-power cues alone hit a physical **Fresnel diffraction limit** beyond roughly `0.5 s` prior to blockage onset, making reactive or RF-only prediction ineffective at `1.0–2.0 s` lead times. GeoSense-Fusion addresses this gap by combining **causal object detection**, **multi-object tracking**, **approximate 2D image-space LOS corridor geometry**, and **multimodal temporal modeling** (camera trajectory cues, 64-beam mmWave received power, and 2D LiDAR BEV summaries) to predict future blockage probabilities strictly from past and current observations.

---

## Key Contributions

1. **Strictly Causal Image-Space Trajectory Pipeline (`src/geosense/data/los_geometry.py`):** Extracts `27` per-object trajectory/corridor features (`OBJ_FEAT_COLS`) and `20` frame-level LOS summary features (`LOS_FRAME_COLS`) anchored to Train/Val-derived normalized 2D corridors (`configs/link_annotations.yaml`) without claiming unverified 3D metric calibration.
2. **Leakage & Shortcut Remediation (Phase 0):** Removed non-causal `.bfill()` in RF power preprocessing (replaced with causal `.ffill()` + `.fillna(0.0)`), excluded session-identifying illumination shortcuts (`vis_brightness`, `vis_contrast`, `vis_sharpness`), split contiguous episodes across timestamp gaps, and verified `<= -0.111 s` onset offset across `s24–s29`.
3. **Multi-Object Geometry-Aware Fusion Models (`src/geosense/models/trajectory_models.py`):** Benchmarked `7` trajectory architectures and temporal histories (`T = 10, 27, 45`), introducing `GeomAwareMultiObjectFusion` (`Noisy-OR` per-object head fused with gated multimodal scene context) alongside a camera-only trajectory model (`p11_2_cam_traj_only_ens3`).
4. **Honest Negative Findings & Physical Limits:** Preserved verified negative experiments—end-to-end pixel CNN overfitting (`EfficientNet-B0`/`ResNet-18`), `Power-64` causal denoising saturation (`0.3521` vs `0.3516` Test `y_1`), and `2D-LiDAR` scalar corridor overfitting (`0.4455` vs `0.6659` Test `y_1`)—rather than pruning lower-scoring baselines.
5. **Decoupled 3D Digital Twin Demo (`geosense-fusion-web/`):** Provides a self-contained browser visualization illustrating TX–RX LOS obstruction, kinematic look-ahead, and proactive relay switching concepts with explicit labeling separating synthetic logic from trained Python models.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["DeepSense6G Input Streams (Local, Not Bundled)"]
        RGB["RGB Camera Frames"]
        PWR["64-Beam mmWave Power"]
        LID["2D LiDAR Scans (s24-s29)"]
        GPS["GPS Metadata"]
    end

    subgraph Perception["Causal Perception & Tracking (Python)"]
        DET["YOLOv8s @ 416 Detector"]
        TRK["DeepSORT / ByteTrack"]
        LOS["Image-Space LOS & TTI\n(los_geometry.py: 27 obj + 20 frame)"]
    end

    subgraph Features["Causal Multimodal Feature Streams"]
        RF["Causal RF Features\n(ffill, diffs, rolling stats)"]
        BEV["2D LiDAR Corridor Features"]
        CTX["Dense Flow & Scene Context\n(VISION_V2_NOBCS)"]
    end

    subgraph Models["PyTorch Temporal & Fusion Models"]
        OBJ["Per-Object TCN / Noisy-OR"]
        FUS["Gated / Unified Fusion\n(T = 10 / 27 / 45)"]
        CAL["Validation Platt Calibration\n(y_0.5, y_1, y_2)"]
    end

    subgraph Eval["Evaluation & Simulation"]
        MET["PR-AUC, ROC-AUC, ECE,\nLead-Time Recall, Block Bootstrap"]
        SIM["Discrete Event-Level\nHandoff Simulator"]
    end

    subgraph Twin["Standalone Browser Demo (Separate)"]
        WEB["geosense-fusion-web\n(React + Three.js Synthetic Kinematics)"]
    end

    RGB --> DET --> TRK --> LOS --> OBJ
    RGB --> CTX --> FUS
    PWR --> RF --> FUS
    LID --> BEV --> FUS
    GPS --> FUS
    OBJ --> FUS --> CAL --> MET --> SIM
```

---

## End-to-End Processing Pipeline

1. **Archive Audit & Indexing:** `scripts/validate_and_index_real_data.py` validates raw DeepSense6G archives (`33` ZIPs; `s22` excluded as a byte-identical duplicate of `s21`; `s9, s31–s34` isolated as non-blockage auxiliary tasks).
2. **Episode Segmentation & Causal Cleaning:** `scripts/build_real_datasets.py` builds timestamp-ordered episodes separated at gaps (`max_dt <= 2.0 s`), masks invalid negative labels to `NaN`, and computes `y_0.5`, `y_1`, and `y_2` future blockage targets.
3. **Feature Engineering & Shortcut Removal:** `scripts/engineer_and_select_features.py` produces causal RF (`POWER_FEATS` + `POWER_V2`), dense motion (`VISION_V2_NOBCS`), GPS, quality, and `2D LiDAR` features.
4. **Object Detection & Tracking:** `scripts/phase26_extract_detections.py` extracts `yolov8s @ 416` (`conf=0.2`) bounding boxes into per-scenario caches, tracked causally with `DeepSORT` (`ds20`/`ds25`) or `ByteTrack` (`bt20`).
5. **Corridor Geometry & Trajectory Kinematics:** `src/geosense/data/los_geometry.py` projects ground-contact points `(gx, gy)` against normalized `[0, 1]^2` corridors in `configs/link_annotations.yaml` to compute signed distance, closing velocity, clipped `TTI`, dwell estimate, and velocity uncertainty.
6. **Training, Validation Calibration & Evaluation:** Multi-seed PyTorch models are selected and Platt-calibrated strictly on validation `[20, 28]`, then evaluated with `src/geosense/evaluation/blockage_metrics.py` using PR-AUC, ROC-AUC, ECE, FA/min-budget recall, 4-bucket lead-time recall, contiguous episode block-bootstrap CIs, and discrete handoff simulation.

---

## Dataset & Feature Engineering

Raw DeepSense6G archives, extracted sensor frames, derived `.pkl`/`.npz` caches, and dataset-dependent normalization statistics (`norm_stats*.json`, `los_norm_stats.json`) are **not** included in this repository (kept local and gitignored). Only lightweight split manifests (`data/splits/real_data/**/split_manifest.json`) are tracked. See [`data/README.md`](data/README.md) for complete schemas, local regeneration commands, and redistribution status.

- **Explicit Blockage-Labelled Scenarios (`12` unique):** `s16–s21`, `s24–s29` (`s22 == s21` excluded).
- **Auxiliary Non-Blockage Scenarios:** `s9, s31–s34` (contain radar/3D LiDAR beam data without blockage labels).
- **No Metric 3D Calibration:** `0 / 33` local DeepSense6G archives contain camera intrinsics (`K`) or `T_cam_lidar` extrinsics. All geometric corridors operate strictly in **normalized 2D image space `[0, 1]^2`**, derived only from Train/Val delta heatmaps (`s17, s20, s25, s28`) or Train/Val median priors (other scenarios).
- **Configured Splits (`configs/real_data.yaml`):**
  - **MM6 (`multimodal_6_scenarios` / `v2`):** train `[17, 25]`, val `[20, 28]`, test `[21, 24]`.
  - **MM6 Held-Out Scenarios (Phase 26):** `[18, 29]` (`1,303` events, `213,777` `y_1` frames).
  - **ALL11 (`all_11_scenarios_sensor`):** train `[17, 18, 19, 25, 26, 29]`, val `[20, 28]`, test `[21, 24, 27]`.

> **Holdout Scope Disclosure:** Scenarios `18` and `29` were **held out from the MM6 model training protocol** (`[17, 25]` train, `[20, 28]` val, `[21, 24]` test) and used median corridor priors with zero label tuning. However, they are **NOT universally unseen across all historical experiments**: both `s18` and `s29` appear in the **`all_11_scenarios_sensor` training split** (Phases 22–25 and initial Phase 26 Power-64 scaling) and in Phase 0.2 label-onset audit montages.

---

## Detection & Tracking

- **Detector Upgrade:** Moving from `yolov8n @ 320` (`2.75%` Night recall in Phase 0.5 audit) to `yolov8s @ 416` (`conf=0.2`) reduced Day `s17` zero-track frames to `33.85%`. Far-field Night frames remain sparse, so `GeomAwareMultiObjectFusion` retains fallback access to dense optical-flow/motion context (`VISION_V2_NOBCS`).
- **Tracker Comparison (`results/real_data/phase26/phase2_3_4/phase2_3_4_results.json`):** `ByteTrack` (`bt20`) reduced `<=3`-frame track fragmentation (`52.47%` vs `80.68%` for `DeepSORT ds20`) and achieved higher Test `y_1` PR-AUC (`0.7191`), while `ds20` was selected on Validation (`0.6250` vs `0.6215` at `T=10`).

---

## Geometry-Aware Trajectory Prediction

`src/geosense/data/los_geometry.py` constructs causal per-object feature tensors (`27` features/slot: box geometry, confidence, class flags, track age, causal velocity/acceleration, distance and closing velocity toward the TX–RX segment, `inv_tti`, estimated dwell time, projected crossing `y`, velocity uncertainty `1 / sqrt(track_age)`, and a smooth proximity proxy) alongside `20` frame-level LOS aggregates (object counts, minimum distances, approaching count, platoon pairs, opposing approach, person-vehicle coexistence, and nearest-object attributes).

---

## Multimodal Fusion & Temporal Models

Implemented in `src/geosense/models/` (`trajectory_models.py`, `phase24_models.py`, `phase25_models.py`, `fusion.py`, `temporal.py`):

- **`GeomAwareMultiObjectFusion` (`7_geom_multi_obj_fusion`, `T=27`, `111K` params):** Combines a masked per-object causal TCN (`Noisy-OR` aggregation) with modality-gated scene context (`VISION_V2_NOBCS` + RF/LiDAR/GPS).
- **Camera-Trajectory Finalist (`p11_2_cam_traj_only`, `T=27`, `focal_g1.5`, `78K` params):** Camera-trajectory-only branch with validation Platt calibration.
- **Historical & Synthetic Baselines:** `GRU`, `CNN-LSTM`, `TCN`, `Selective SSM`, `GatedFusion`, `CrossAttn`, `MoE`, plus `EfficientNet-B0` / `ResNet-18` RGB-crop baselines (Phase 5) and synthetic EKF/LOS/MRF models.

Saved Phase 26 PyTorch checkpoints (15 `.pt` files, `6.74 MB`) and `los_norm_stats.json` are **kept local and gitignored** under `checkpoints/phase26/` (not committed pending release approval); see [Section 9](#reproducibility) and `.gitignore` for checkpoint status.

---

## Evaluation Methodology & Verified Results

### A. Trained ML Models on Real DeepSense6G (`1.0 s` PR-AUC Primary Metric)

All values below are cross-checked against authoritative saved files (`results/real_data/phase26/phase9_to_12/phase9_to_12_results.json`, `results/real_data/phase26/phase2_3_4/phase2_3_4_results.json`, `results/real_data/phase22/unified/phase22_unified_summary.json`, `reports/PHASE26_MODEL_COMPARISON.csv`, and `results/experiment_ledger.csv`).

| Model | Track / Loss / Seeds | MM6 Val `[20, 28]` `y_1` | MM6 Test `[21, 24]` `y_0.5 / y_1 / y_2` | MM6 Held-Out `[18, 29]` `y_0.5 / y_1 / y_2` | Evidence Status |
|---|---|---:|---|---|---|
| `p26_geom_fusion_p4_ens3` | `wbce, T=27`, 3-seed ens | `0.6640` (`ECE 0.0052`) | `0.7782 / 0.7381 / 0.5583` | `0.7177 / 0.7174 / 0.5603` (`s18=0.7155, s29=0.7362`) | Summary CSV/ledger + local/gitignored `.pt` ckpts; **raw `p4_champion_final_eval.json` missing** |
| `p11_2_cam_traj_only_ens3` | `focal_g1.5, T=27`, 3-seed ens | `0.6417` (`ECE 0.0019`) | **`0.7745` / `0.7194` / `0.5406`** | `0.6993 / 0.7223 / 0.5407` (`s18=0.7337, s29=0.6947`) | **Verified** (`phase9_to_12_results.json`) |
| `p11_7_full_geom_fusion_ens3` | `focal_g1.5, T=27`, 3-seed ens | `0.6138` (`ECE 0.0087`) | `0.7814 / 0.6788 / 0.4922` | `0.7137 / 0.6812 / 0.5373` (`s18=0.7264, s29=0.6017`) | **Verified** (`phase9_to_12_results.json`) |
| `7_geom_multi_obj_fusion` | `T=27`, 3-seed mean | `0.6532 ± 0.0069` | `0.7655 / 0.7264 ± 0.0058 / 0.5476` | — | **Verified** (`phase2_3_4_results.json`) |
| `mm6_all_gated_tcn_d48` | P22 baseline, `s0` / 3-seed mean | — | `s0: 0.7535 / 0.7020 / 0.5346` · 3-seed: `0.7517 / 0.7053 ± 0.0239 / 0.5225` | — | **Verified** (`phase22_unified_summary.json`) |
| `mm6_all_cross_attn_tcn_s0` | P22, single seed `s0` | — | `0.7753 / 0.7456 / 0.5748` | — | **Verified** (`experiment_ledger.csv`; omitted from prior headline table) |

**Notes on Fairness & Metric Definitions:**
- Prior reports listed `p11_2_cam_traj_only_ens3` Test `y_0.5 / y_2` as `0.7751 / 0.5396`; the authoritative raw file `phase9_to_12_results.json` records **`0.7745 / 0.5406`**.
- Prior headline claims compared the 3-seed ensemble `p26_geom_fusion_p4_ens3` against single-seed `mm6_all_gated_tcn_d48_s0` (`0.7020`), rather than the 3-seed mean (`0.7053`). Additionally, single-seed `mm6_all_cross_attn_tcn_s0` reached `0.7456` `y_1` (`0.5748` `y_2`) on Test `[21, 24]`.
- On MM6 held-out `[18, 29]` (`1,303` events), distinguish **event-level** vs **frame-level** recall:
  - `p11_2_cam_traj_only_ens3` (`phase9_to_12_results.json`): event recall `<0.5 / 0.5–1 / 1–1.5 / 1.5–2 s` = `92.17% / 76.24% / 23.91% / 8.06%`; frame recall = `86.42% / 51.43% / 13.04% / 4.01%`.
  - `p11_7_full_geom_fusion_ens3` (`phase9_to_12_results.json`): event recall = `95.01% / 79.78% / 28.51% / 13.75%`; frame recall = `91.04% / 57.00% / 17.57% / 7.66%`.
  - `p26_geom_fusion_p4_ens3` (summary reports/CSV only; raw JSON missing): reported event recall `94.09% / 80.18% / 26.21% / 10.78%`; CSV frame recall `89.48% / 55.04% / 15.59%`.

### B. Discrete Event-Level Simulated Handoff Results (Simulation Only)

Generated by the causal handoff simulator in `src/geosense/evaluation/blockage_metrics.py` — **not live RF hardware**:

- `p11_2_cam_traj_only_ens3` on `[18, 29]` (`phase9_to_12_results.json`):
  - Val threshold `0.450`: **`85.21%` outage reduction** (`93.71%` detection, `4.799 FA/min`).
  - Operating point `<=2 FA/min` (threshold `0.656`): **`86.81%` outage reduction** (`89.33%` detection, `1.723 FA/min`). Higher threshold reduces false-alarm interruption penalties, producing higher net simulated outage reduction.
- `p11_7_full_geom_fusion_ens3` on `[18, 29]`: `80.38%` outage reduction at `8.217 FA/min` (val threshold `0.250`); `87.85%` at `1.765 FA/min` (`thr=0.656`).

### C. Preserved Negative Experimental Findings

- **End-to-End Pixel CNNs (Phase 5):** `EfficientNet-B0` and `ResNet-18` (whole-frame, LOS crop, multi-frame) scored `0.1043–0.3034` Test `y_1` due to appearance overfitting across `2` training street scenes.
- **Power-64 Causal Denoising (Phase 6):** `all11_p26_hybrid_tcn` (`0.3521 ± 0.0012`) tied `all11_p25_hybrid_tcn` (`0.3516 ± 0.0006`; paired Test `-0.0009 [-0.0053, +0.0035]`), indicating a physical Fresnel diffraction limit beyond `~0.5 s`.
- **2D LiDAR Corridor Scalars (Phase 7):** Adding `17` extra corridor motion scalars degraded Test `y_1` from `0.6659` to `0.4455` (paired `-0.2178 [-0.2622, -0.1780]`) via overfitting on `s25`.
- **Focal Full Fusion vs Phase 22 Baseline (Phase 11):** `p11_7_full_geom_fusion_ens3` scored `-0.0572 [-0.0812, -0.0308]` `y_1` vs Phase 22 `mm6_gated_tcn` 3-seed ensemble (`phase9_to_12_results.json`).

### D. Synthetic Simulation Pipeline (`results/SYNTHETIC_BENCHMARK.md`)

Separate controlled synthetic experiments (`camera_model`, `PnP`, `EKF`, `LOS`, `MRF`, `Selective SSM`, handoff simulator) verify pipeline mechanics under exact ground truth. They **do not** measure DeepSense6G real-world accuracy. See [`results/SYNTHETIC_BENCHMARK.md`](results/SYNTHETIC_BENCHMARK.md).

---

## Digital Twin Demonstration

`geosense-fusion-web/` is a standalone React 19 + Vite 8 + Three.js procedural road scene depicting synthetic vehicles, pedestrians, TX/RX masts, an alternate relay mast, and proactive route switching.

- **Important:** It contains **no trained model inference** and **no DeepSense6G data**. Detection overlays and `0.5 / 1.0 / 2.0 s` forecasts come from deterministic kinematic calculations in `geosense-fusion-web/src/hooks/useSimulation.js`.
- See [`geosense-fusion-web/README.md`](geosense-fusion-web/README.md) for frontend details.

---

## Repository Structure

```text
GeoSense-Fusion/
├── .gitignore
├── CHANGELOG.md
├── IMPLEMENTATION_STATUS.md
├── README.md
├── REPRODUCE.md
├── pyproject.toml
├── requirements.txt
├── requirements-geometry.txt
├── requirements-vision.txt
├── configs/                    # project.yaml, real_data.yaml, link_annotations.yaml
├── data/
│   ├── README.md               # Dataset schemas, splits, permissions & regeneration guide
│   └── splits/real_data/       # Lightweight split_manifest.json files only (norm_stats gitignored)
├── src/geosense/               # Core Python package (81 modules)
├── scripts/                    # Pipeline, training, evaluation & setup scripts
├── tests/                      # 21 pytest suites (causality, geometry, metrics, models)
├── notebooks/                  # 12 structured notebooks (00–11)
├── geosense-fusion-web/        # Standalone React + Three.js synthetic digital twin
├── docs/                       # Architecture, real-data guide & v0.4 synthetic reference
├── reports/                    # Research reports & summary CSV registries (no raw JPGs)
├── results/                    # Deduplicated experiment ledger & JSON/CSV/PNG summaries
├── checkpoints/.gitkeep        # Local checkpoints & los_norm_stats.json are gitignored
└── artifacts/.gitkeep
```

---

## Installation & Execution Instructions

### Python Backend (Windows PowerShell)

`pyproject.toml` targets **Python `>=3.11,<3.13`**.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e . --no-deps

# Optional extras (only if running YOLO detection extraction or contrib OpenCV modules)
pip install -r requirements-vision.txt
# pip install -r requirements-geometry.txt  # Note: may conflict with opencv-python

# Run test suite (requires torch, pytest, etc. installed)
python -m pytest -q
```

### Python Backend (Linux / macOS)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest -q
```

### Digital Twin Frontend (`geosense-fusion-web/`)

Requires **Node.js `22.12+`**.

```bash
cd geosense-fusion-web
npm install
npm run dev      # Local dev server (typically http://localhost:5173)
npm run build    # Production bundle
npm run preview  # Preview production bundle
```

---

## Reproducibility

1. All Phase 22–25 and Phase 26 scripts resolve paths portably via `Path(__file__).resolve().parents[1]` (no hardcoded drive letters).
2. Re-running real-data training or evaluation requires downloading authorized DeepSense6G archives and generating local processed datasets first (see [`data/README.md`](data/README.md) and [`REPRODUCE.md`](REPRODUCE.md)).
3. **Missing Runtime Artifacts & Excluded Normalization Statistics Notice:**
   - Raw DeepSense6G archives, derived `.pkl`/`.npz` caches, unapproved model checkpoints (`checkpoints/phase26/*.pt`), dataset-dependent normalization statistics (`norm_stats*.json`, `los_norm_stats.json`), and sample-level frame manifests (`results/real_data/phase0/detector_audit_sample_500.json`, `results/real_data/phase0/hand_labels_200.json`) are intentionally excluded from this repository (kept local via `.gitignore`).
   - In this publication copy, only the embedded normalization-stat keys were stripped from two aggregate result JSONs while leaving all evaluation metrics unchanged: `los_norm_stats` from `results/real_data/phase26/phase2_3_4/phase2_3_4_results.json`, and `norm_v2_summary` from `results/real_data/phase24/phase24_diagnostics.json`.
   - `results/real_data/phase26/phase2_3_4/p4_champion_final_eval.json` was not present on disk in either audited workspace and cannot be independently inspected here.
   - `results/experiment_ledger.csv` has been deduplicated (`86` → `74` unique experiment IDs, `0` metric conflicts).

---

## Limitations & Future Work

- **No Metric 3D Calibration:** `0 / 33` local DeepSense6G archives include intrinsics (`K`) or `T_cam_lidar` extrinsics; all LOS corridors are approximate 2D image-space priors.
- **Early-Warning Physical Horizon (`1.5–2.0 s`):** Event recall drops steeply beyond `1.0 s` (`8–14%` at `1.5–2.0 s`) due to upstream field-of-view limits, far-field Night detection sparsity, and unpredictable vehicle maneuvers.
- **Limited Training Street Diversity:** MM6 trains on only `2` scenarios (`s17` Day, `s25` Night), limiting end-to-end visual CNNs and risking scene overfitting.
- **Simulation-Only Handoffs:** Outage reduction and handoff metrics reflect discrete causal simulation without live RF channel feedback or hardware switching tests.
- **Radar Blockage Gap:** Supervised FMCW radar blockage (`Scenario 30`) is login-gated upstream; local radar/3D-LiDAR scenarios (`s9, s31–s34`) carry no blockage labels.
- **Future Directions:** Multi-camera / V2X upstream kinematics, calibrated stereo/LiDAR depth extrinsics, Night-IR/low-light detectors, hardware-in-the-loop mmWave testbeds, and connecting the browser digital twin to a live Python inference API.

---

## Team Members

- **Kunala Neha Lakshmi** (`KunalaNehaLakshmi`)
- **Ponugoti Sai Mahesh** (`PonugotiSaiMahesh`)
- **Mutyala Aditya Ram** (`MutyalaAdityaRam`)

*(Individual role labels are intentionally omitted because none are documented in repository metadata.)*

---

## References & Dataset Acknowledgement

- **DeepSense6G Dataset:** Alkhateeb et al., *DeepSense 6G: A Large-Scale Real-World Multi-Modal Sensing and Communication Dataset*, Arizona State University Wireless Intelligence Lab — <https://www.deepsense6g.net/>. Users must register and comply with DeepSense6G terms of use before downloading or redistributing derived data.
- **Proactive Vision/LiDAR Blockage Literature:** Charan & Alkhateeb (2022), *Computer Vision Aided Blockage Prediction in Real-World Millimeter Wave Systems*; Demirhan & Alkhateeb, *Radar-Aided Blockage Prediction* (<https://github.com/umut-demirhan/Radar-aided-blockage-prediction>).
- **Perception & Tracking:** Ultralytics YOLOv8, ByteTrack, and DeepSORT.
- **Repository License:** Pending team confirmation (no `LICENSE` file is included yet).
