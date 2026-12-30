# Phase 26 Root-Cause Diagnosis Report (`PHASE26_ROOT_CAUSE_REPORT.md`)

**Sources:** `FIX_PHASE_0.md`, `PHASE26_LABEL_TIMING_AUDIT.md`, `../results/real_data/phase0/{baseline_rescore,error_analysis,learning_curve,detector_audit,shortcut_audit}.json`, and `../results/real_data/phase26/p0_p1_audit.json`.

---

## 1. What We Investigated & Verified

We audited all `7` Phase 22/24/25 baseline tracks (`0.0000` diff reproduction against stored checkpoints/predictions) and ran controlled diagnostics targeting why early-warning recall collapses from **`0.847` (`<0.5 s`) -> `0.577` (`0.5–1.0 s`) -> `0.112` (`1.0–2.0 s`)**.

---

## 2. Quantitative Root Causes

| # | Root Cause | Direct Measurement Evidence | Impact on Early Blockage Prediction |
|---|---|---|---|
| **1** | **Input-Limited Representation, NOT Data-Limited** | Learning curve (`phase0_4_learning_curve.py`, 3 seeds): `25%` (`218` events) `Val y_1 = 0.6200 ± 0.0131` vs `50%` (`0.6155`) vs `100%` (`874` events, `0.6159 ± 0.0087`). Paired Val diff `100% vs 25% = -0.0061` (`95% CI [-0.0200, +0.0070]`, includes 0). | Collecting more frames with the same summary features yields zero validation headroom. |
| **2** | **Detector Misses & Night Blindness (`72%` of all misses)** | Error breakdown (`mm6_all_gated_tcn_d48_s0`, `1,065` misses): `no_yolo_det` frames (`794` pos) suffer **`86.52%` miss rate** (`687` misses = `64.51%` of all FNs); `person_only` has **`53.38%` miss rate**. On `500` frames, `yolov8n @ 320` achieves **`2.75%` Night recall** (`5/182`) vs `yolov8s @ 640` (`98.4%` zero-track night frames). | Distant approaching vehicles (especially at `1–2 s` lead or dusk/night) produce zero detector boxes, forcing near-onset fallback only when objects grow large (`<0.5 s`). |
| **3** | **No Link-Relative Corridor Geometry or Crossing Kinematics** | `63.85%` (`544 / 852`) of false alarms occur at `>2 s` before onset, with `vehicle_only` (`8.16%` FP rate) and `person+vehicle` (`23.26%` FP rate). Features summarize counts/max-area without TX–RX image corridor coordinates or time-to-corridor crossing. | Passing non-crossing vehicles look identical to link-crossing vehicles until the last `0.5 s`, driving false alarms up and `1–2 s` precision down. |
| **4** | **Short Frame-Count Windows Across Heterogeneous Cadences (`5–12 Hz`)** | Fixed `T = 10` frames covers only `0.83 s` at `12 Hz` (`s17/18`), `1.11 s` at `9 Hz` (`s24–29`), and `2.0 s` at `5 Hz` (`s21`). Frame-summary vectors also lose per-track velocity continuity. | Model sees `< 1 s` of motion kinematics on 9–12 Hz scenarios when trying to forecast `1.0–2.0 s` ahead. |
| **5** | **Session-Identity Shortcuts & Non-Causal Cleaning Defects** | Chronological probe (`shortcut_audit.json`): `vis_brightness`, `vis_contrast`, `vis_sharpness` alone predict episode ID at **`40.91%`** (`7.0x` chance). Removing them gave paired Test diff `+0.0047 [-0.0064, +0.0198]` (`no_bcs` `0.7212` vs `with_bcs` `0.7053`). Prior `.bfill()` in `real_features.py` leaked from valid future frames at episode starts (now fixed). | Raw illumination/contrast cues bias training splits without helping real generalization. |
| **6** | **Systematic `-1` Frame Power-vs-Label Offset in `s24–29`** | `s24, s25, s26, s28, s29` show `-0.111 s` (`-1` frame) median earlier RX power drop vs `s16–21` (`0.000 s`). | Accounts for boundary calibration jitter at `<0.5 s`, NOT `1–2 s` weakness. |

---

## 3. What Did NOT Hold Up Under Audit

- Label timing error is **not** a multi-second offset (`max median offset = -0.111 s`).
- Data quantity (`218 -> 874` events) is **not** the primary bottleneck.
- Stationary-camera `0.0 px` epipolar residual was a vacuous zero-baseline artifact (`PHASE22_CAMERA_GEOMETRY_REPORT.md` retracted).

---

## 4. Prioritized Engineering Roadmap (Phases 2–12)

1. **Image-Space LOS Corridor + Per-Object Trajectory Networks (Phases 2–3):** Explicit TX/RX link corridor, ground-contact distance, closing velocity toward corridor, causal time-to-cross (`TTI`), uncertainty masks, and variable-count track sequence pooling (`Noisy-OR / Attn / Geometry TCN`).
2. **Longer Causal History (`1 / 3 / 5 s`) & End-to-End Visual Baselines (Phases 1.5, 4–5):** Test `yolov8s` detection recall & trajectory quality + `ResNet-18` / `EfficientNet-B0` crop CNNs directly on `multimodal_6_scenarios_v2`.
3. **Power-64 Realistic Noise Hardening & Camera+LiDAR Image-Space Fusion (Phases 6–7).**
4. **Scenario-Grouped CV, Unburned Holdout `[18, 29]`, Calibration & Operational Pareto Handoff (Phases 8–12).**
