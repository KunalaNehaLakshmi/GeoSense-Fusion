# Phase 26 Compute, Edge Latency & Deployment Tradeoff Report (`PHASE26_DEPLOYMENT_TRADEOFF_REPORT.md`)

**Sources:** Benchmarked live on NVIDIA GeForce RTX 4050 Laptop GPU & host CPU (`geosense.models`), `../results/real_data/phase26/object_cache/extraction_meta.json`, and `PHASE26_EVENT_LEVEL_EVALUATION.csv`.

---

## 1. Measured Model Footprint & Single-Sample Temporal Inference Latency

| Architecture | History `T` | Parameters | GPU Latency (`ms`) | CPU Latency (`ms`) | Test / Locked `y_1` PR-AUC | Deployment Role |
|---|---:|---:|---:|---:|---|---|
| `1_frame_summary_gru` | 10 | 15,363 | **0.426** | **0.849** | `0.698 / —` | Ultra-lightweight baseline |
| `2_per_obj_gru` | 10 | 16,278 | 1.368 | 1.000 | `0.578 / —` | Per-object only (weak Night) |
| `3_per_obj_causal_tcn` | 10 | 30,390 | 2.406 | 1.953 | `0.572 / —` | Causal per-object TCN |
| `4_traj_transformer` | 10 | 40,708 | 2.215 | 1.345 | `0.591 / —` | Multi-object self-attention |
| `5_object_set_temporal` | 10 | 21,411 | 1.098 | 1.172 | `0.700 / —` | DeepSets + GRU |
| `6_geom_aware_traj_tcn` | 27 | 59,289 | 3.641 | 3.310 | `0.697 / —` | Camera geometry TCN |
| `6_geom_aware_traj_tcn` | 45 | 59,289 | 3.505 | 2.897 | `0.695 / —` | `~5 s` camera geometry TCN |
| **`7_cam_traj_only_fusion`** (`p11_2`) | **27** | **78,349** | **5.032** | **4.639** | **`0.719 / 0.722`** (ens3) | **Recommended single-modality edge model** |
| **`7_geom_multi_obj_fusion`** (`p4`) | **27** | **111,469** | **6.035** | **5.348** | **`0.738 / 0.717`** (ens3) | **Recommended multimodal fusion model** |
| `Power64HybridPredictor` (RF) | 10 | 105,539 | 2.862 | 3.339 | `0.352 / —` | RF-only / camera-outage fallback |
| `effnet_b0_224` (Pixel CNN) | 1 | 5,288,548 | 10.021 | 21.930 | `0.188–0.303 / —` | **Rejected** (`47x` larger, `-0.44` PR-AUC) |
| `resnet18_224` (Pixel CNN) | 1 | 11,689,512 | 2.774 | 18.967 | `0.143 / —` | **Rejected** (`105x` larger, `-0.59` PR-AUC) |

### End-to-End Pipeline Budget (`9 Hz` Sensor Frame = `111.1 ms` Period)
- **`yolov8s @ 416` detection throughput:** Measured **`73.5–220.7 fps`** (`4.5–13.6 ms/frame`) on RTX 4050.
- **Temporal prediction head (`p4` / `p11_2`):** `5.0–6.0 ms` on GPU (`4.6–5.3 ms` on CPU) — **`< 6%` of the 9 Hz frame interval (`111 ms`)**. Even a 3-seed ensemble runs in **`~15–18 ms`**, easily leaving headroom inside real-time base-station control loops.
- **Parameter savings:** Phase 26 trajectory models use **`78K–111K` parameters**—`67x–105x` fewer parameters than `ResNet-18` (`11.7M`) while scoring **`+0.42–0.59` higher PR-AUC** on unseen scenes.

---

## 2. Operational Operating-Point Tradeoff (Simulation-Only Handoff Controller)

From `PHASE26_EVENT_LEVEL_EVALUATION.csv` (`p26_geom_fusion_p4_ens3` & `p11_2_cam_traj_only_ens3`):

| Budget / Policy | Test `[21, 24]` (`p4` / `p11_2`) | Locked `[18, 29]` (`p4` / `p11_2`) | Operational Guidance |
|---|---|---|---|
| **Strict Low-Overhead (`<= 2 FA/min`)** | Det `73.1%` / —, Sim OutRed `69.7%` | Det `74.6%` / **`89.3%`**, Sim OutRed `73.0%` / **`86.8%`** | Use **`p11_2_cam_traj_only_ens3`** when false-handoff airtime penalty is strict (`FA/min = 1.72` -> `89.3%` event catch) |
| **Balanced Default (`Val F1` + `k=2` Dwell)** | Det `83.4–83.6%`, Sim OutRed `74.2–78.7%` | Det `93.7–95.2%`, Sim OutRed `83.4–85.2%` | Best everyday trade-off: `~2.6–4.8 FA/min` with `83–85%` simulated outage reduction |
| **High-Protection (`<= 6 FA/min`)** | Det **`88.2%`**, Sim OutRed **`78.3%`** | Det **`94.3–94.9%`**, Sim OutRed **`84.6%`** | Recommended for safety-critical or dual-connectivity (`DC`) pre-beam activation |
| **Camera Blind Fallback (`Power64`)** | Test `y_0.5 = 0.570, y_1 = 0.352` | Val `y_0.5 = 0.426, y_1 = 0.334` | Engage only at `<0.5 s` emergency reactive trigger when camera detections are lost |
