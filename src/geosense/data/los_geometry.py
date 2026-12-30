"""Phase 2.2 & 2.3: Causal Image-Space Line-of-Sight (LOS) Geometry & Per-Object Trajectory Features.

All geometric coordinates live strictly in normalized image space [0, 1]^2 anchored to
the scenario's approximate image-space corridor in `configs/link_annotations.yaml`.
No metric 3D distance or unverified calibration matrix is assumed.
All velocity, acceleration, TTI, and intersection features are strictly causal
(computed from past and current observations within the same contiguous track/episode).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..perception.byte_tracker import ByteTracker
from ..perception.detector import Detection
from ..perception.tracking import DeepSORTTracker

OBJ_FEAT_COLS = [
    "present",            # 0: 1 if valid tracked object in slot else 0
    "gx",                 # 1: bottom-center ground-contact x in [0, 1]
    "gy",                 # 2: bottom-center ground-contact y2 in [0, 1]
    "cx",                 # 3: box center x
    "cy",                 # 4: box center y
    "w",                  # 5: box width
    "h",                  # 6: box height
    "area",               # 7: w * h
    "conf",               # 8: detector confidence
    "is_person",          # 9: 1.0 if COCO class == 0
    "is_vehicle",         # 10: 1.0 if COCO class in {1,2,3,5,7}
    "track_age_norm",     # 11: min(age, 50) / 50.0
    "vel_valid",          # 12: 1.0 iff age >= 2 and dt > 1e-3
    "vx",                 # 13: causal dx/dt (norm-x / s)
    "vy",                 # 14: causal dy/dt (norm-y / s)
    "speed",              # 15: hypot(vx, vy)
    "ax",                 # 16: causal dvx/dt (valid iff age >= 3)
    "dist_to_link_seg",   # 17: Euclidean dist from ground-contact (gx, gy) to TX-RX segment
    "signed_dx_link",     # 18: gx - link_x(gy) (negative left of link, positive right)
    "dist_to_corridor",   # 19: signed distance to corridor AABB/poly (<0 inside corridor)
    "v_toward_link",      # 20: causal closing speed toward LOS (-d|signed_dx_link|/dt)
    "tti_valid",          # 21: 1.0 iff vel_valid and v_toward_link > 0.015 and |dx| > 0
    "inv_tti",            # 22: 1 / (0.2 + clipped_tti) when tti_valid (0 if moving away/stopped)
    "time_in_corridor",   # 23: estimated dwell time (corridor_w + w) / max(|vx|, 0.05) clipped [0, 10]
    "pred_cross_y",       # 24: projected y when crossing link_x (masked 0 unless tti_valid)
    "vel_uncertainty",    # 25: 1 / sqrt(track_age) uncertainty proxy (lower = steadier track)
    "geom_risk_proxy",    # 26: smooth spatial+TTI proximity probability proxy in [0, 1]
]

LOS_FRAME_COLS = [
    "los_n_objects",
    "los_n_inside_corridor",
    "los_n_approaching",
    "los_min_dist",
    "los_min_corridor_dist",
    "los_max_v_toward",
    "los_max_inv_tti",
    "los_min_tti_clipped",
    "los_max_geom_risk",
    "los_platoon_pair_count",
    "los_opposing_approach",
    "los_person_veh_coexist",
    "los_mean_vel_unc",
    "los_frac_vel_valid",
    "los_max_dwell_est",
    "los_corridor_occ_area",
    "los_nearest_obj_vx",
    "los_nearest_obj_area",
    "los_nearest_obj_age",
    "los_nearest_obj_is_veh",
]


@dataclass(frozen=True)
class LinkCorridor:
    tx_xy: tuple[float, float]
    rx_xy: tuple[float, float]
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def corridor_width(self) -> float:
        return max(self.x_max - self.x_min, 0.05)


def load_link_corridors(yaml_path: str | Path) -> dict[int, LinkCorridor]:
    cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    out: dict[int, LinkCorridor] = {}
    for _, sc in cfg.get("scenarios", {}).items():
        sid = int(sc["scenario_id"])
        poly = sc["corridor_polygon_norm"]
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        out[sid] = LinkCorridor(
            tx_xy=(float(sc["tx_norm_xy"][0]), float(sc["tx_norm_xy"][1])),
            rx_xy=(float(sc["rx_norm_xy"][0]), float(sc["rx_norm_xy"][1])),
            x_min=min(xs), x_max=max(xs), y_min=min(ys), y_max=max(ys),
        )
    return out


def point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    """Return (euclidean_dist, signed_side_perp) of (px, py) to segment (ax, ay)->(bx, by)."""
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-12:
        return float(np.hypot(px - ax, py - ay)), 0.0
    t = float(np.clip(((px - ax) * abx + (py - ay) * aby) / denom, 0.0, 1.0))
    projx, projy = ax + t * abx, ay + t * aby
    dist = float(np.hypot(px - projx, py - projy))
    cross = abx * (py - ay) - aby * (px - ax)
    side = float(np.sign(cross)) if abs(cross) > 1e-9 else 0.0
    return dist, side


def link_x_at_y(py: float, corridor: LinkCorridor) -> float:
    ax, ay = corridor.tx_xy
    bx, by = corridor.rx_xy
    if abs(by - ay) < 1e-6:
        return 0.5 * (ax + bx)
    alpha = float(np.clip((py - ay) / (by - ay), -0.5, 1.5))
    return float(np.clip(ax + alpha * (bx - ax), 0.0, 1.0))


def signed_corridor_box_distance(px: float, py: float, c: LinkCorridor) -> float:
    """Negative inside corridor AABB (depth inside), positive outside (Euclidean distance to box)."""
    dx = max(c.x_min - px, 0.0, px - c.x_max)
    dy = max(c.y_min - py, 0.0, py - c.y_max)
    out_d = float(np.hypot(dx, dy))
    if out_d > 0.0:
        return out_d
    # Inside box: negative distance to nearest boundary edge
    return -float(min(px - c.x_min, c.x_max - px, py - c.y_min, c.y_max - py))


def extract_episode_los_tracks(
    dets_arr: np.ndarray,
    t_sec: np.ndarray,
    corridor: LinkCorridor,
    tracker_kind: str = "deepsort",
    conf_thr: float = 0.20,
    max_tracks: int = 8,
    min_hits: int = 2,
    max_age: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run tracker + build strictly causal per-object sequence tensor (N, K, F_OBJ), frame summary (N, F_LOS),
    and persistent track_ids `(N, K)` so temporal windows stay strictly aligned to the same track ID.
    """
    n = len(dets_arr)
    f_obj = len(OBJ_FEAT_COLS)
    f_los = len(LOS_FRAME_COLS)
    obj_tensor = np.zeros((n, max_tracks, f_obj), dtype=np.float32)
    los_frame = np.zeros((n, f_los), dtype=np.float32)
    track_ids = np.full((n, max_tracks), -1, dtype=np.int32)

    if tracker_kind == "deepsort":
        trk = DeepSORTTracker(max_age=max_age, min_hits=min_hits)
    elif tracker_kind == "bytetrack":
        trk = ByteTracker(high_thresh=max(conf_thr, 0.25), low_thresh=0.08, max_age=max_age, min_hits=1)
    else:
        raise ValueError(f"Unknown tracker_kind: {tracker_kind}")

    # Causal per-track previous observations keyed by track_id
    prev_state: dict[int, dict[str, float]] = {}
    track_lengths: dict[int, int] = {}

    for i in range(n):
        t_cur = float(t_sec[i]) if np.isfinite(t_sec[i]) else float(i * 0.111)
        frame_dets = []
        for slot in range(dets_arr.shape[1]):
            cf = float(dets_arr[i, slot, 4])
            if cf < conf_thr:
                continue
            x1, y1, x2, y2 = [float(v) for v in dets_arr[i, slot, :4]]
            if x2 <= x1 + 1e-4 or y2 <= y1 + 1e-4:
                continue
            cid = int(round(float(dets_arr[i, slot, 5])))
            # Scale normalized coords to 1000x1000 pseudo-pixels so Kalman filter Q/R scales well
            frame_dets.append(Detection(xyxy=(x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0), confidence=cf, class_id=cid))

        upd = trk.update(frame_dets)
        active_tracks = upd[0] if tracker_kind == "bytetrack" else upd
        if not active_tracks:
            # Default min distances when 0 objects detected (encoded far + zero validity)
            los_frame[i, 3] = 1.0  # los_min_dist
            los_frame[i, 4] = 1.0  # los_min_corridor_dist
            los_frame[i, 7] = 10.0  # los_min_tti_clipped
            continue

        cur_objs = []
        for t in active_tracks:
            tid = int(t.track_id)
            track_lengths[tid] = track_lengths.get(tid, 0) + 1
            bx = t.box
            x1 = float(np.clip(bx[0] / 1000.0, 0.0, 1.0))
            y1 = float(np.clip(bx[1] / 1000.0, 0.0, 1.0))
            x2 = float(np.clip(bx[2] / 1000.0, 0.0, 1.0))
            y2 = float(np.clip(bx[3] / 1000.0, 0.0, 1.0))
            w = max(x2 - x1, 1e-4)
            h = max(y2 - y1, 1e-4)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            gx, gy = cx, y2  # ground-contact approximation (bottom center)
            area = w * h
            conf = float(np.clip(t.confidence, 0.0, 1.0))
            cid = int(t.class_id)
            is_person = 1.0 if cid == 0 else 0.0
            is_veh = 1.0 if cid in {1, 2, 3, 5, 7} else 0.0
            age = int(track_lengths[tid])

            d_seg, _ = point_to_segment_distance(gx, gy, corridor.tx_xy[0], corridor.tx_xy[1], corridor.rx_xy[0], corridor.rx_xy[1])
            lx = link_x_at_y(gy, corridor)
            signed_dx = gx - lx
            abs_dx = abs(signed_dx)
            d_corr = signed_corridor_box_distance(gx, gy, corridor)

            # Causal kinematics from track's own past observations only
            vel_valid = 0.0
            vx = vy = speed = ax = v_toward = 0.0
            tti_valid = 0.0
            inv_tti = 0.0
            pred_cross_y = 0.0
            dwell = float(np.clip(corridor.corridor_width / 0.1, 0.0, 10.0))

            ps = prev_state.get(tid)
            if ps is not None:
                dt = t_cur - ps["t"]
                if 1e-3 < dt <= 2.5:
                    vel_valid = 1.0
                    vx = float(np.clip((gx - ps["gx"]) / dt, -2.5, 2.5))
                    vy = float(np.clip((gy - ps["gy"]) / dt, -2.5, 2.5))
                    speed = float(np.hypot(vx, vy))
                    if ps["vel_valid"] > 0.5:
                        ax = float(np.clip((vx - ps["vx"]) / dt, -10.0, 10.0))
                    # Causal closing rate toward link corridor x
                    v_toward = float(np.clip((ps["abs_dx"] - abs_dx) / dt, -2.5, 2.5))
                    dwell = float(np.clip((corridor.corridor_width + w) / max(abs(vx), 0.05), 0.0, 10.0))
                    if abs_dx <= 0.02 or d_corr < 0.0:
                        tti_valid = 1.0
                        inv_tti = 1.0 / 0.2  # already inside corridor
                        pred_cross_y = gy
                    elif v_toward > 0.015:
                        tti_s = float(np.clip(abs_dx / v_toward, 0.0, 10.0))
                        tti_valid = 1.0
                        inv_tti = 1.0 / (0.2 + tti_s)
                        pred_cross_y = float(np.clip(gy + vy * tti_s, 0.0, 1.0))

            vel_unc = float(1.0 / np.sqrt(max(age, 1)))
            # Smooth intersection probability proxy combining lateral closeness, TTI urgency, & object width
            sigma_x = max(0.06, 0.75 * w + 0.5 * corridor.corridor_width)
            spatial_prox = float(np.exp(-0.5 * (max(d_corr, 0.0) / sigma_x) ** 2))
            tti_boost = float(np.clip(inv_tti / 2.0, 0.0, 1.0)) if tti_valid > 0.5 else 0.0
            geom_risk = float(np.clip(0.5 * spatial_prox + 0.5 * tti_boost, 0.0, 1.0)) if (d_corr < 0 or tti_valid > 0.5) else float(0.4 * spatial_prox)

            vec = np.array([
                1.0, gx, gy, cx, cy, w, h, area, conf, is_person, is_veh,
                min(age, 50) / 50.0, vel_valid, vx, vy, speed, ax,
                d_seg, signed_dx, d_corr, v_toward, tti_valid, inv_tti,
                dwell, pred_cross_y, vel_unc, geom_risk,
            ], dtype=np.float32)

            prev_state[tid] = {"t": t_cur, "gx": gx, "gy": gy, "abs_dx": abs_dx, "vx": vx, "vel_valid": vel_valid}
            cur_objs.append((geom_risk, -d_seg, tid, vec))

        # Keep top-K objects ranked strictly causally by highest instantaneous link risk / closest distance
        cur_objs.sort(key=lambda r: (r[0], r[1]), reverse=True)
        k_keep = min(len(cur_objs), max_tracks)
        vecs = np.stack([cur_objs[k][3] for k in range(k_keep)], axis=0)
        obj_tensor[i, :k_keep, :] = vecs
        track_ids[i, :k_keep] = [cur_objs[k][2] for k in range(k_keep)]

        # Frame-level multi-object LOS + interaction features
        d_segs = vecs[:, 17]
        d_corrs = vecs[:, 19]
        vtows = vecs[:, 20]
        inv_ttis = vecs[:, 22]
        tti_valids = vecs[:, 21]
        dwells = vecs[:, 23]
        v_uncs = vecs[:, 25]
        g_risks = vecs[:, 26]
        v_valids = vecs[:, 12]
        vxs = vecs[:, 13]
        gxs = vecs[:, 1]
        sdxs = vecs[:, 18]
        areas = vecs[:, 7]
        is_p = vecs[:, 9]
        is_v = vecs[:, 10]

        n_inside = int((d_corrs <= 0.0).sum())
        n_appr = int((vtows > 0.015).sum())
        max_inv_tti = float(inv_ttis.max())
        min_tti = float((1.0 / max_inv_tti - 0.2)) if max_inv_tti > 0.05 else 10.0

        # Platoon pairs: 2+ objects within 0.18 width moving in same vx direction
        platoon_cnt = 0
        if k_keep >= 2:
            for a in range(k_keep):
                for b in range(a + 1, k_keep):
                    if abs(gxs[a] - gxs[b]) < 0.18 and vxs[a] * vxs[b] > 0.002:
                        platoon_cnt += 1

        opp_appr = float(((sdxs < -0.02) & (vtows > 0.015)).any() and ((sdxs > 0.02) & (vtows > 0.015)).any())
        pv_coexist = float((is_p.sum() > 0) and (is_v.sum() > 0))
        nearest_k = int(np.argmin(d_segs))
        inside_area = float(areas[d_corrs <= 0.02].sum())

        los_frame[i] = np.array([
            float(k_keep), float(n_inside), float(n_appr),
            float(d_segs.min()), float(d_corrs.min()),
            float(vtows.max()), max_inv_tti, float(np.clip(min_tti, 0.0, 10.0)),
            float(g_risks.max()), float(platoon_cnt), opp_appr, pv_coexist,
            float(v_uncs.mean()), float(v_valids.mean()), float(dwells.max()),
            inside_area, float(vxs[nearest_k]), float(areas[nearest_k]),
            float(vecs[nearest_k, 11]), float(is_v[nearest_k]),
        ], dtype=np.float32)

    durs = list(track_lengths.values())
    diag = {
        "n_frames": n,
        "n_unique_tracks": len(durs),
        "mean_track_len_frames": round(float(np.mean(durs)), 2) if durs else 0.0,
        "short_frag_le3_frac": round(float(np.mean([d <= 3 for d in durs])), 4) if durs else 0.0,
        "zero_track_frame_frac": round(float((obj_tensor[:, 0, 0] < 0.5).mean()), 4),
    }
    return obj_tensor, los_frame, track_ids, diag


def build_track_aligned_windows(
    obj_tensor: np.ndarray,
    track_ids: np.ndarray,
    end_indices: np.ndarray,
    win_len: int,
    max_tracks: int = 8,
) -> np.ndarray:
    """Gather causal `(len(end_indices), win_len, max_tracks, F_OBJ)` windows where each slot k
    follows the SAME persistent `track_id` present at target frame `end_idx` across `[end_idx-win_len+1 .. end_idx]`.
    """
    m = len(end_indices)
    f = obj_tensor.shape[2]
    out = np.zeros((m, win_len, max_tracks, f), dtype=np.float32)
    for r, ei in enumerate(end_indices):
        cur_tids = track_ids[ei]
        w_start = ei - win_len + 1
        win_tids = track_ids[w_start : ei + 1]   # (T, K)
        win_feats = obj_tensor[w_start : ei + 1]  # (T, K, F)
        for k in range(max_tracks):
            tid = int(cur_tids[k])
            if tid < 0:
                break
            # Find where this exact track_id appeared inside [w_start..ei]
            t_idx, s_idx = np.where(win_tids == tid)
            out[r, t_idx, k, :] = win_feats[t_idx, s_idx, :]
    return out


def enrich_yolo_trk_from_dets(ep_df, dets_ep: np.ndarray):
    """Populate raw YOLO + DeepSORT summary columns directly from cached YOLOv8s boxes for uncached scenarios."""
    g = ep_df.copy().reset_index(drop=True)
    n_rows = len(g)
    trk = DeepSORTTracker(max_age=15, min_hits=2)
    prev_centers: dict[int, tuple[float, float]] = {}
    cols_vals = {
        "yolo_n_det": np.zeros(n_rows, dtype=np.float32),
        "yolo_person_cnt": np.zeros(n_rows, dtype=np.float32),
        "yolo_veh_cnt": np.zeros(n_rows, dtype=np.float32),
        "yolo_max_conf": np.zeros(n_rows, dtype=np.float32),
        "yolo_max_area": np.zeros(n_rows, dtype=np.float32),
        "yolo_max_h": np.zeros(n_rows, dtype=np.float32),
        "yolo_center_occ": np.zeros(n_rows, dtype=np.float32),
        "yolo_center_conf": np.zeros(n_rows, dtype=np.float32),
        "yolo_center_area": np.zeros(n_rows, dtype=np.float32),
        "yolo_center_h": np.zeros(n_rows, dtype=np.float32),
        "yolo_min_cdist": np.ones(n_rows, dtype=np.float32),
        "trk_n_active": np.zeros(n_rows, dtype=np.float32),
        "trk_center_vx": np.zeros(n_rows, dtype=np.float32),
        "trk_center_vy": np.zeros(n_rows, dtype=np.float32),
        "trk_center_closing": np.zeros(n_rows, dtype=np.float32),
    }
    for i in range(n_rows):
        det_list = []
        n_per = n_veh = 0
        mconf = marea = mh = cocc = cconf = carea = ch = 0.0
        mcd = 1.0
        for s in range(dets_ep.shape[1]):
            cf = float(dets_ep[i, s, 4])
            if cf < 0.25:
                continue
            nx1, ny1, nx2, ny2 = [float(v) for v in dets_ep[i, s, :4]]
            bw, bh = max(0.0, nx2 - nx1), max(0.0, ny2 - ny1)
            area = bw * bh
            if area <= 1e-6:
                continue
            cl = int(round(float(dets_ep[i, s, 5])))
            cx = 0.5 * (nx1 + nx2)
            cd = abs(cx - 0.5)
            mcd = min(mcd, cd)
            mconf = max(mconf, cf)
            marea = max(marea, area)
            mh = max(mh, bh)
            if cl == 0:
                n_per += 1
            else:
                n_veh += 1
            ix = max(0.0, min(nx2, 0.65) - max(nx1, 0.35))
            occ = ix / max(bw, 1e-6) if bw > 0 else 0.0
            if occ > 0 or cd < 0.2:
                cocc = max(cocc, occ)
                cconf = max(cconf, cf)
                carea = max(carea, area)
                ch = max(ch, bh)
            det_list.append(Detection((nx1, ny1, nx2, ny2), cf, cl))
        tracks = trk.update(det_list)
        cvx = cvy = cclose = 0.0
        bcd = 1e9
        new_c = {}
        for tr in tracks:
            tx1, ty1, tx2, ty2 = tr.box
            tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
            new_c[tr.track_id] = (tcx, tcy)
            if tr.track_id in prev_centers:
                px, py = prev_centers[tr.track_id]
                vx, vy = tcx - px, tcy - py
                cd = abs(tcx - 0.5)
                if cd < bcd:
                    bcd = cd
                    cvx, cvy = vx, vy
                    cclose = -np.sign(tcx - 0.5) * vx if abs(tcx - 0.5) > 1e-3 else 0.0
        prev_centers = new_c
        cols_vals["yolo_n_det"][i] = float(n_per + n_veh)
        cols_vals["yolo_person_cnt"][i] = float(n_per)
        cols_vals["yolo_veh_cnt"][i] = float(n_veh)
        cols_vals["yolo_max_conf"][i] = float(mconf)
        cols_vals["yolo_max_area"][i] = float(marea)
        cols_vals["yolo_max_h"][i] = float(mh)
        cols_vals["yolo_center_occ"][i] = float(cocc)
        cols_vals["yolo_center_conf"][i] = float(cconf)
        cols_vals["yolo_center_area"][i] = float(carea)
        cols_vals["yolo_center_h"][i] = float(ch)
        cols_vals["yolo_min_cdist"][i] = float(mcd)
        cols_vals["trk_n_active"][i] = float(len(tracks))
        cols_vals["trk_center_vx"][i] = float(cvx)
        cols_vals["trk_center_vy"][i] = float(cvy)
        cols_vals["trk_center_closing"][i] = float(cclose)
    for k, v in cols_vals.items():
        g[k] = v
    g["cam_ok"] = 1.0
    return g
