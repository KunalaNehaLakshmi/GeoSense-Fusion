# Phase 26 Image-Space LOS Geometry Design (`PHASE26_LOS_GEOMETRY_DESIGN.md`)

**Sources:** `../configs/link_annotations.yaml`, `../src/geosense/data/los_geometry.py`, `PHASE26_CAMERA_SCENE_ANNOTATIONS/`, and `../results/real_data/phase26/phase2_3_4/phase2_3_4_results.json`.

---

## 1. Strict Honesty Boundary: Image-Space Prior Only (NOT Metric 3D)

Zero DeepSense6G archives (`0 / 33`) contain camera intrinsics `K`, extrinsics `T_cam_lidar`, checkerboard captures, or surveyor distances. All LOS geometry in Phase 26 is therefore formulated **strictly in normalized 2D camera image coordinates** `[0, 1]^2` anchored to `configs/link_annotations.yaml`, with `within_ep_median_orb_disp_px` camera-stability auditing:
- Within every single episode, camera ORB median displacement is `0.0–1.0 px` (`static_within_lt_2px = true`), proving a fixed tripod within an episode.
- Across episodes in multi-episode scenarios (`s16–s20`), cross-episode ORB shift is large (`232–741 px`, e.g., `s16` episodes `1..9`), confirming different tripod placements between sessions.

---

## 2. Annotated 2D LOS Corridors (`configs/link_annotations.yaml`)

Each scenario in `configs/link_annotations.yaml` defines normalized TX–RX anchor coordinates (`tx_norm_xy`, `rx_norm_xy`) and a 4-vertex `corridor_polygon_norm` derived **exclusively from Train/Val blockage-onset foreground/detection delta heatmaps** (never tuned on Test `[21, 24]` or Locked Holdout `[18, 29]`):
- **Train/Val scenario corridors:** `s17` (`tx=(0.407, 0.368)`, `rx=(0.250, 0.648)`), `s20` (`tx=(0.462, 0.378)`, `rx=(0.487, 0.658)`), `s25` (`tx=(0.440, 0.565)`, `rx=(0.567, 0.845)`), `s28` (`tx=(0.422, 0.481)`, `rx=(0.392, 0.761)`). Unseen Test/Holdout scenarios (`s16, s18, s19, s21, s24, s26, s27, s29`) use the Train/Val median scenario corridor prior (`tx=(0.431, 0.429)`, `rx=(0.440, 0.710)`, box `x in [0.331, 0.540]`, `y in [0.369, 0.770]`).
- **Visual overlays:** Saved under `PHASE26_CAMERA_SCENE_ANNOTATIONS/` (`s17_corridor_overlay.jpg`, `s20_corridor_overlay.jpg`, `s21_corridor_overlay.jpg`, `s24_corridor_overlay.jpg`, `s25_corridor_overlay.jpg`, `s28_corridor_overlay.jpg`, and `scene_annotations_summary.json`).

---

## 3. Causal 2D Kinematics & Trajectory Features (`src/geosense/data/los_geometry.py`)

Using ground-contact box coordinates `(gx, gy) = (cx, y2)` rather than box center `(cx, cy)` reduces perspective foreshortening bias when vehicles pass through the Fresnel corridor:

- **27 Per-Object Features (`OBJ_FEAT_COLS`, `K_MAX = 8` tracks):**
  - **Presence & geometry (`0–10`):** `present`, `gx`, `gy`, `cx`, `cy`, `w`, `h`, `area`, `conf`, `is_person`, `is_vehicle`.
  - **Strictly causal kinematics (`11–16`):** `track_age_norm`, `vel_valid` (`age >= 2` and `dt > 1e-3`), `vx = dx/dt`, `vy = dy/dt`, `speed = hypot(vx, vy)`, `ax = dvx/dt` (`age >= 3`). Zero future frames are read.
  - **LOS link interaction (`17–26`):** `dist_to_link_seg`, `signed_dx_link`, `dist_to_corridor` (negative inside polygon/AABB), `v_toward_link` (closing speed toward TX–RX link), `tti_valid`, `inv_tti = 1 / (0.2 + clipped_tti)` when approaching, `time_in_corridor` (dwell estimate `(corridor_w + w) / max(|vx|, 0.05)`), `pred_cross_y`, `vel_uncertainty = 1 / sqrt(track_age)`, and smooth proximity+TTI `geom_risk_proxy`.
- **20 Frame Interaction Features (`LOS_FRAME_COLS`):**
  `los_n_objects`, `los_n_inside_corridor`, `los_n_approaching`, `los_min_dist`, `los_min_corridor_dist`, `los_max_v_toward`, `los_max_inv_tti`, `los_min_tti_clipped`, `los_max_geom_risk`, `los_platoon_pair_count`, `los_opposing_approach`, `los_person_veh_coexist`, `los_mean_vel_unc`, `los_frac_vel_valid`, `los_max_dwell_est`, `los_corridor_occ_area`, `los_nearest_obj_vx`, `los_nearest_obj_area`, `los_nearest_obj_age`, `los_nearest_obj_is_veh`.

---

## 4. What Geometry Contributed & Where It Is Bounded

1. Explicit `Noisy-OR` per-object geometry fusion (`7_geom_multi_obj_fusion` at `T=27`, 3-seed ensemble) raised MM6 Test `1 s` PR-AUC from `0.7053` (`mm6_all_gated_tcn_d48` `s0` `+0.0361`, paired block-bootstrap `95% CI [+0.0163, +0.0660]`, excludes zero) to **`0.7381`**, with **`s24 = 0.8099`** (Test) and Locked Holdout `[18, 29]` **`y1 = 0.7174`**, `y2 = 0.5603`.
2. In Phase 12 single-feature-group ablation on `p11_7_full_geom_fusion` (`Test y1 clean = 0.6788`): dropping `vel_tti` dropped `Test y1` to `0.6648` (`-0.0140`) and dropping `opt_flow` dropped `Test y1` to `0.6658` (`-0.0130`), while `ablate_geom_corr` (`0.6813`) slightly shifted threshold calibration (`F1 0.5678 -> 0.6217`) because per-object coordinates (`gx, gy, w, vx`) still retained implicit screen location inside the neural encoder.
3. Because corridors are single-view 2D priors rather than calibrated metric 3D cones, **depth ambiguity remains** whenever cross-episode camera viewpoint shifts occur (`s17` -> `s20` -> `s21`).
