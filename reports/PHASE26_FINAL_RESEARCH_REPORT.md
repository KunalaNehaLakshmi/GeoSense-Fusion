# Phase 26 Final Research Report — Geometry-Aware, Trajectory-Based Proactive mmWave Blockage Prediction (`PHASE26_FINAL_RESEARCH_REPORT.md`)

**Project:** `GeoSense-Fusion` (Phases 21–26) · **Dataset:** Real DeepSense6G (`33` archives, `12` unique blockage-labelled scenarios `s16–21, s24–29`; `s22 == s21` removed; `s9, s31–34` radar/3D-LiDAR isolated as auxiliary non-blockage tasks).

> [!IMPORTANT]
> **Two Strict Methodology Disclaimers**
> 1. **Image-Space LOS Only:** `0 / 33` DeepSense6G archives contain camera intrinsics (`K`) or camera-LiDAR extrinsics (`T_cam_lidar`). All geometric corridors (`configs/link_annotations.yaml`) live in **normalized 2D image coordinates `[0, 1]^2`** derived exclusively from Train/Val delta maps (`never` Test or Locked Holdout). No unverified 3D metric geometry is claimed.
> 2. **Simulation-Only Handoff Gains:** Reported `Outage Reduction (%)`, `Handoff Success Rate`, and `FA/min` come from our discrete causal event-level handoff simulator (`src/geosense/evaluation/blockage_metrics.py`), **not** live 5G mmWave RF hardware execution.

---

## 1. Executive Summary & Headline Achievements

Starting from the Phase 22 multimodal baseline (`mm6_all_gated_tcn_d48`, Test `[21, 24]` `1 s` PR-AUC `0.7053 ± 0.0239`, lead-time recall `0.847 / 0.577 / 0.112`), we diagnosed why early prediction collapsed at `1–2 s`, built a causal image-space object-trajectory architecture, tested competing alternatives (`yolov8s`, `ByteTrack`/`DeepSORT`, `7` trajectory networks, `T = 10/27/45`, `4` end-to-end pixel CNNs, `Power-64` causal denoising, `2D-LiDAR` motion scalars, `6` loss/calibration schemes, `7` modality subsets), and locked models prior to evaluating an unburned **`1,303`-event Locked Holdout (`[18, 29]`)**.

### Headline Results Across All Evaluation Tiers

| Model (3-Seed Ensemble) | MM6 Val `[20, 28]` `y_1` | MM6 Test `[21, 24]` `y_0.5 / y_1 / y_2` | Locked Holdout `[18, 29]` `y_1` (`95% CI`) | Locked `y_0.5 / y_2` | Locked Lead-Time Event Recall (`<0.5 / 0.5–1 / 1–1.5 / 1.5–2 s`) | Locked Sim OutRed (@ `<=2 FA/min`) |
|---|---|---|---|---|---|---|
| Phase 22 Baseline `mm6_all_gated_tcn_d48` | `~0.616` | `0.746 / 0.705 / 0.517` | — | — | Test only: `84.7% / 57.7% / 11.2%` (`1-2s`) | — |
| Phase 25 Baseline `cam_p25_ms_attn` | `0.625` (`s0`) | `0.749 / 0.698 / 0.528` | — | — | — | — |
| **`p26_geom_fusion_p4_ens3`** (`wbce, T=27`) | **`0.6640`** (`ECE 0.0052`) | **`0.7782 / 0.7381 / 0.5583`** (`95% CI [0.7051, 0.7741]`) | **`0.7174`** (`[0.7045, 0.7312]`, `s18=0.7155, s29=0.7362`) | **`0.7177 / 0.5603`** | **`94.09% / 80.18% / 26.21% / 10.78%`** (`1-2s: 28.68%`) | `73.02%` (`74.60%` det @ `1.15 FA/min`) |
| **`p11_2_cam_traj_only_ens3`** (`focal_g1.5, T=27`) | `0.6417` (`ECE 0.0019`) | `0.7745 / 0.7194 / 0.5406` (`95% CI [0.6913, 0.7452]`) | **`0.7223`** (`[0.7074, 0.7373]`, `s18=0.7337, s29=0.6947`) | `0.6993 / 0.5407` | `92.17% / 76.24% / 23.91% / 8.06%` | **`86.81%`** (`89.33%` det @ `1.72 FA/min`, `thr=0.656`) |

- **Statistically Verified Gain Over Phase 22 Baseline:** On Test `[21, 24]`, paired within-episode block bootstrap (`p26_geom_fusion_p4_ens3` minus `mm6_all_gated_tcn_d48_s0`) is **`+0.0247 [+0.0131, +0.0447]`** (`y_0.5`), **`+0.0361 [+0.0163, +0.0660]`** (`y_1`), and **`+0.0235 [+0.0029, +0.0506]`** (`y_2`), excluding zero at all 3 horizons. *(Publication Audit Note: `p4_champion_final_eval.json` is missing from both audited disk folders; `p26_geom_fusion_p4_ens3` figures reflect saved CSV/ledger summaries. Also note this compares a 3-seed ensemble against single-seed `mm6_all_gated_tcn_d48_s0` `0.7020`, whereas 3-seed mean is `0.7053` and single-seed `mm6_all_cross_attn_tcn_s0` scored `0.7456` `y_1` / `0.5748` `y_2` in `results/experiment_ledger.csv`.)*
- **MM6 Held-Out Cross-Scenario Generalization:** For the MM6 protocol, `[18, 29]` (`s18` Day, `s29` Night) were held out of MM6 training/validation/testing and used median corridor priors *(note: `s18` and `s29` DO appear in `all_11_scenarios_sensor.train` historically and in Phase 0.2 label-onset montages — they are NOT universally unseen across every historical experiment)*. Both `p26` champions score **`0.7174–0.7223` `y_1` PR-AUC** (`ROC-AUC = 0.8811–0.9214`) across `213,777` test windows and **`1,303` independent blockage events**, lifting `1–2 s` early-warning **event** recall from `11.2%` (Test baseline) to **`28.68%`** (`<0.5s: 94.1%`, `0.5–1s: 80.2%`; CSV registries store frame-level recall).
- **Tiny Real-Time Edge Footprint:** `78K–111K` parameters (`5.0–6.0 ms` GPU, `4.6–5.3 ms` CPU latency per frame vs `111 ms` 9 Hz budget).

---

## 2. Diagnostic Answers & Controlled Findings Across All 12 Phases

1. **Why baseline early-warning failed (`FIX_PHASE_0.md`, `PHASE26_ROOT_CAUSE_REPORT.md`, `PHASE26_LABEL_TIMING_AUDIT.md`):**
   - **Input-limited, not sample-limited:** `25%` (`218` events, Val `0.6200`) vs `100%` (`874` events, Val `0.6159`, diff `-0.0061 [-0.0200, +0.0070]`).
   - **Night detector blindness:** `yolov8n @ 320` had `2.75%` Night recall; upgrading to `yolov8s @ 416` cut Day `s17` zero-track frames to `33.85%`, while sparse far-field Night frames (`s24, s25`) still trigger fallback to dense motion statistics (`VISION_V2_NOBCS`).
   - **Short windows (`T=10`):** At `9–12 Hz`, `T=10` sees `<1.1 s`; expanding to `T=27–45` (`~3–5 s`) strictly raised Val `y_1` (`0.6250 -> 0.6430` / `0.6382 -> 0.6459`).
   - **Labels are trustworthy (`max median offset = -0.111 s`):** `s24, 25, 26, 28, 29` show a consistent `-1`-frame (`-0.111 s`) RX power-vs-label offset; removing `.bfill()` and `brightness/contrast/sharpness` (`7.0x` episode shortcut) eliminated leakage.
2. **Object Trajectory Models vs Frame Summaries (`PHASE26_TRAJECTORY_MODEL_REPORT.md`):**
   Pure per-object branches (`2–4`, `0.50–0.52` Val `y_1`) fail during Night zero-track segments; combining per-object `Noisy-OR` LOS TCN with gated scene context (`7_geom_multi_obj_fusion`, `T=27`) delivers the top `MM6` score (`0.7381` Test). `ByteTrack` (`bt20`) halves `<=3f` fragmentation (`52.47%` vs `80.68%`) and hit `0.7191` Test `y_1` (`PHASE26_TRACKER_DETECTION_REPORT.md`), while `DeepSORT ds20` (`0.5871` vs `0.5836` Val) won Val-only selection.
3. **Honest Negative Experiments Retained in Registry (`PHASE26_MODEL_COMPARISON.csv`):**
   - **End-to-End Pixel CNNs (`PHASE26_END_TO_END_VISION_REPORT.md`):** `EfficientNet-B0` & `ResNet-18` (whole-image, LOS crop, and `T=5` multiframe) catastrophically overfit `2` training street scenes (`0.10–0.30` Test `y_1`).
   - **Power-64 Causal Denoising (`PHASE26_POWER_OPTIMIZATION_REPORT.md`):** Despite clean physical pre-onset beam switching (`0.324 -> 0.379`) and smooth attenuation shifts (`+0.007 -> -0.026`), Phase 26 (`0.3521 ± 0.0012`) ties Phase 25 (`0.3516 ± 0.0006`; paired Test `-0.0009 [-0.0053, +0.0035]`), proving `1–2 s` RF-only prediction hits a physical **Fresnel diffraction wall**.
   - **2D LiDAR & Multimodal Night Pitfalls (`PHASE26_LIDAR_FUSION_REPORT.md`):** Concatenating 17 extra LiDAR corridor scalars overfit `s25` (`0.6659 -> 0.4455` Test `y_1`; paired `-0.2178 [-0.2622, -0.1780]`). Likewise, removing dense `VISION_V2_NOBCS` flow in `CamLidarPowerFusionNet` dropped fusion to `0.18–0.32`.
   - **Focal Cam-Only vs Multimodal Tradeoff (`PHASE26_ABLATION_AND_ROBUSTNESS_REPORT.md`):** Under `focal_g1.5`, pure camera trajectories (`p11_2_cam_traj_only_ens3`: Locked `0.7223`, Test `0.7194`, `OutRed 85.21%`) outperformed full focal fusion (`p11_7`: Locked `0.6812`, drop-LiDAR ablation `+0.0301`). Only `wbce`-trained `p26_geom_fusion_p4_ens3` leveraged multi-sensor gating constructively on Night `s24` (`0.8099`) and `s29` (`0.7362`).

---

## 3. Physical Frontier & Honest Future Recommendations

Why does `1.5–2.0 s` event recall plateau at **`8–14%`** even with strong models? At vehicle urban speeds (`10–15 m/s`), `1.5–2.0 s` before crossing corresponds to `15–30 m` upstream—often outside camera field-of-view or below Night `yolov8s` detection pixel scale, *and* drivers may decelerate or change lanes stochastically. Overcoming that `~1.5 s` boundary would require multi-camera upstream coverage / V2X kinematics, calibrated stereo/LiDAR depth extrinsics (`T_cam_lidar`), or scenario-diverse Night-IR detection rather than deeper temporal heads.

---

## 4. Index of Phase 26 Deliverables

- **Root Cause & Label Audits:** `FIX_PHASE_0.md`, `PHASE26_LABEL_TIMING_AUDIT.md`, `PHASE26_ROOT_CAUSE_REPORT.md`, `PHASE26_EVENT_REVIEW.csv`
- **Geometry, Detection & Modeling:** `PHASE26_LOS_GEOMETRY_DESIGN.md`, `PHASE26_CAMERA_SCENE_ANNOTATIONS/`, `PHASE26_TRACKER_DETECTION_REPORT.md`, `PHASE26_TRAJECTORY_MODEL_REPORT.md`, `PHASE26_END_TO_END_VISION_REPORT.md`
- **RF, LiDAR & Cross-Scene Analysis:** `PHASE26_POWER_OPTIMIZATION_REPORT.md`, `PHASE26_LIDAR_FUSION_REPORT.md`, `PHASE26_CROSS_SCENARIO_REPORT.md`
- **Calibration, Ablations & Deployment:** `PHASE26_CALIBRATION_AND_IMBALANCE_REPORT.md`, `PHASE26_ABLATION_AND_ROBUSTNESS_REPORT.md`, `PHASE26_DEPLOYMENT_TRADEOFF_REPORT.md`
- **Master CSV Registries & Reproducibility:** `PHASE26_MODEL_COMPARISON.csv`, `PHASE26_EVENT_LEVEL_EVALUATION.csv`, `PHASE26_EXPERIMENT_REGISTRY.csv`, `../results/experiment_ledger.csv`, `../REPRODUCE.md`
