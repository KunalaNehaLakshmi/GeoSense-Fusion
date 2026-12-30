"""Run ONE sequence through every stage and return a per-frame feature table + diagnostics.

Stages (all causal - frame k only uses data up to k):
 render -> weather -> pixel segmentation detector -> optical flow -> DeepSORT -> ground-plane geometry ->
 radar / LiDAR / GPS processing -> four EKF world trackers (camera-only, radar-only, lidar-only, fused)
 -> Monte-Carlo LOS blockage probability -> feature vectors per modality + exact ground-truth labels.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from ..data.labels import future_event_labels
from ..data.synchronization import nearest_timestamp_join
from ..geometry.camera_model import CameraModel
from ..geometry.los import LOSLink, blockage_probability
from ..geometry.world_tracker import WorldTracker, CLASS_GEOMETRY
from ..perception.augment import weather_augment
from ..perception.classical_detector import MOGDetector
from ..perception.optical_flow import dense_optical_flow, box_flow_summary
from ..perception.tracking import DeepSORTTracker
from ..sensors.lidar import cluster_points
from ..sim import scene as S
from .calibration import CLASSES, ClassVoter, MeasurementCalibration, class_features, metric_height

HORIZONS = (0.1, 0.5, 1.0)
VARIANTS = ("cam", "rad", "lid", "fus")
HALF_WIDTH = {"pedestrian": 0.3, "vehicle": 0.9, "truck": 1.25}
CAM_HEALTH_CONTRAST = 0.12          # binary health flag threshold (clear ~0.30, weather 0.5 ~0.15, weather 0.9 ~0.09; same on every mounting)
GEOM_FEATS = ["p01", "p05", "p10", "ttb", "dlos", "n_near", "close", "n_trk"]


def classify_by_size(w_m, h_m):
    if h_m >= 2.5: return "truck"
    if h_m >= 1.15 and w_m < 1.0: return "pedestrian"
    return "vehicle"


def camera_measurements(tracks, flow, cam: CameraModel, voter=None, class_model=None, calib: MeasurementCalibration | None = None, log=None):
    """DeepSORT tracks -> world-frame camera measurements [(track_id, xy, 2x2 cov, class)] + pixel-box features.
    Geometry: bottom-centre contact point back-projected to the ground plane; class from a trained classifier on METRIC size
    features (or the legacy rule if no model), voted over the track history; contact point shifted to the object centre by the
    class half-width; optional bias / covariance calibration (see processing/calibration.py)."""
    cam_meas = []; pix = []
    for tr in tracks:
        x1, y1, x2, y2 = tr.box; px = np.array([[(x1 + x2) / 2, y2]])
        g = cam.backproject_to_plane(px, 0.0)[0]
        if np.isnan(g).any(): continue
        rng_m = float(np.linalg.norm(g[:2] - cam.C[:2])); fx = cam.K[0, 0]; w_m, h_m = (x2 - x1) * rng_m / fx, (y2 - y1) * rng_m / cam.K[1, 1]
        feat = class_features(w_m, h_m, rng_m, x2 - x1, y2 - y1, metric_height(cam, g[:2], [(x1 + x2) / 2, y1]), float(np.arctan2(cam.C[2], rng_m)))
        if class_model is not None: probs = class_model.predict_proba(feat[None])[0]
        else: probs = np.eye(len(CLASSES))[CLASSES.index(classify_by_size(w_m, h_m))]
        cls = voter.vote(tr.track_id, probs) if voter is not None else CLASSES[int(np.argmax(probs))]
        u = (g[:2] - cam.C[:2]) / max(rng_m, 1e-6); z = g[:2] + u * HALF_WIDTH[cls]
        _, cov = cam.ground_point_covariance(px[0], pixel_sigma=2.0); cov = cov + np.diag([0.2 ** 2, 0.15 ** 2])
        if log is not None: log.append({"source": "camera", "z_raw": z.copy(), "R": cov.copy(), "cls": cls, "feat": feat, "tid": tr.track_id})
        if calib is not None: z, cov = calib.apply("camera", cls, z, cov)
        cam_meas.append((tr.track_id, z, cov, cls))
        fl = box_flow_summary(flow, [(x1 / 2, y1 / 2, x2 / 2, y2 / 2)])[0] if flow is not None else {"mean_u": 0, "mean_v": 0}
        pix.append((x1, y1, x2, y2, fl["mean_u"], fl["mean_v"]))
    return cam_meas, pix


def pixel_feature_vector(pix):
    """Calibration-free box features of the 3 boxes nearest the image centre (the 'black-box' baseline input)."""
    pix = sorted(pix, key=lambda b: abs((b[0] + b[2]) / 2 - S.IMG_W / 2)); pv = np.zeros(19)
    for j, b in enumerate(pix[:3]):
        pv[j * 6:(j + 1) * 6] = [(b[0] + b[2]) / 2 / S.IMG_W, (b[1] + b[3]) / 2 / S.IMG_H, (b[2] - b[0]) / S.IMG_W, (b[3] - b[1]) / S.IMG_H, b[4] / 5.0, b[5] / 5.0]
    pv[18] = min(len(pix), 4) / 4.0
    return pv


def _polar_cov(r, az, sr=0.2, saz=0.015):
    J = np.array([[np.cos(az), -r * np.sin(az)], [np.sin(az), r * np.cos(az)]])
    return J @ np.diag([sr ** 2, saz ** 2]) @ J.T


def _geom_features(trackers_out, link, t_now):
    """Aggregate per-track MC probabilities into a fixed-length frame vector."""
    if not trackers_out:
        return np.zeros(len(GEOM_FEATS))
    p = np.zeros(3); ttb = 2.0; dl = 15.0; near = 0; close = 0.0; n = 0
    for tr in trackers_out:
        xy = tr.x[:2]
        if not (-14 <= xy[1] <= 14 and 2 <= xy[0] <= 40): continue
        n += 1; rad, hgt, acc = tr.geometry
        d = float(link.horizontal_distance(xy)); dl = min(dl, d); near += int(d < 10.0)
        if d < 9.0:
            res = blockage_probability(tr.x, tr.P, link, rad, hgt, HORIZONS, accel_std=acc, samples=48, dt=0.1, seed=int(t_now * 1000) % 99991 + tr.track_id)
            p = np.maximum(p, [res["prob"][h] for h in HORIZONS])
            if res["mean_time_to_block"] is not None: ttb = min(ttb, res["mean_time_to_block"])
            # closing speed of the object towards the LOS line
            a, b = link.segment(); ab = b[:2] - a[:2]; nrm = np.array([-ab[1], ab[0]]) / np.linalg.norm(ab)
            side = float((xy - a[:2]) @ nrm); vside = float(tr.x[2:] @ nrm); close = max(close, -np.sign(side) * vside)
    return np.array([*p, 1.0 - min(ttb, 2.0) / 2.0 if ttb < 2.0 else 0.0, dl / 15.0, near / 3.0, np.clip(close, -10, 10) / 10.0, min(n, 4) / 4.0])


def in_outage(outages, sensor, t):
    return any(t0 <= t < t1 for t0, t1 in (outages or {}).get(sensor, ()))


def process_sequence(seed, camera="A", weather=0.0, cfg=None, max_frames=None, return_diagnostics=True, outages=None,
                     class_model=None, calib=None, meas_log=None):
    """outages: {"camera"|"radar"|"lidar": [(t0, t1), ...]} sensor failures (measurements removed, health flag 0, features zeroed).
    class_model / calib: artefacts from processing.calibration.  meas_log: if a list is given, raw (pre-calibration)
    measurements are appended (used only by the calibration fit)."""
    import cv2
    cfg = cfg or S.SceneConfig(); cfg = S.SceneConfig(**{**cfg.__dict__, "weather": weather})
    rng = np.random.default_rng(seed + 7)
    scene = S.build_scene(seed, cfg); t = scene["t"]; n = len(t) if max_frames is None else min(max_frames, len(t))
    cam = S.camera_by_name(camera)
    bg = S.make_background(seed); blocked, loss = S.true_blocked(scene); power = S.rx_power(scene, loss, rng); gps = S.gps_stream(scene, rng)
    gps_df = pd.DataFrame({"time": pd.to_datetime(gps["t"], unit="s", utc=True), "gx": gps["x"], "gy": gps["y"]})
    frames_df = pd.DataFrame({"time": pd.to_datetime(t[:n], unit="s", utc=True)})
    joined = nearest_timestamp_join(frames_df, {"gps": gps_df}, timestamp="time", tolerance="250ms")
    gx = joined["gx"].to_numpy(); gy = joined["gy"].to_numpy()
    det = MOGDetector(); tracker = DeepSORTTracker(max_age=20, min_hits=3); voter = ClassVoter()
    trk = {v: WorldTracker() for v in VARIANTS}
    tx = np.asarray(cfg.tx); tx_xy = tx[:2]
    rows = []; diag = {"gt_err": {v: [] for v in VARIANTS}, "best_err": {v: [] for v in VARIANTS}, "tracks_per_object": {v: [] for v in VARIANTS}, "lidar_oracle": []}
    prev_gray = None; ue_last = np.array([cfg.ue_x, 0.0])
    w = weather
    for k in range(n):
        clean = S.render_frame(scene, k, cam, bg, rng)
        img = weather_augment(clean, fog=0.75 * w, rain=w, brightness=1.0 - 0.45 * w, noise_sigma=7.0 * w, seed=seed * 100003 + k)
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (240, 135))
        contrast = float(small.std() / 64.0)
        cam_down = in_outage(outages, "camera", t[k]); rad_down = in_outage(outages, "radar", t[k]); lid_down = in_outage(outages, "lidar", t[k])
        cam_ok = float((contrast >= CAM_HEALTH_CONTRAST) and not cam_down)
        if k < 25 and not cam_down: det.warm_up(img)
        dets = det.predict(img) if (k >= 8 and not cam_down) else []
        flow = dense_optical_flow(prev_gray, small) if prev_gray is not None else None; prev_gray = small
        tracks = tracker.update(dets)
        n0 = len(meas_log) if meas_log is not None else 0
        cam_meas, pix = camera_measurements(tracks, flow, cam, voter, class_model, calib, meas_log)
        if cam_down: cam_meas, pix = [], []
        # ---- radar
        rad_meas = []
        for r in ([] if rad_down else S.radar_frame(scene, k, rng, w, tx_xy)):
            z = tx_xy + np.array([r["range"] * np.cos(r["azimuth"]), r["range"] * np.sin(r["azimuth"])]); R = _polar_cov(r["range"], r["azimuth"])
            if meas_log is not None: meas_log.append({"source": "radar", "z_raw": z.copy(), "R": R.copy(), "cls": "any", "feat": None, "tid": -1})
            if calib is not None: z, R = calib.apply("radar", "any", z, R)
            rad_meas.append((z, R, r["radial_velocity"], 0.15, tuple(tx_xy)))
        # ---- lidar
        lid_meas = []
        for c in ([] if lid_down else cluster_points(S.lidar_points(scene, k, rng, w, tx_xy), eps=0.9, min_points=6)):
            ext = c["extent"]; cls = "truck" if ext[1] >= 6 else ("vehicle" if ext[1] >= 2.8 else "pedestrian")
            zc = c["centroid"][:2] + np.array([0.7 * HALF_WIDTH[cls], 0.0]); R = np.diag([0.15 ** 2, 0.12 ** 2])      # near-face centroid -> object centre
            if meas_log is not None: meas_log.append({"source": "lidar", "z_raw": zc.copy(), "R": R.copy(), "cls": cls, "feat": None, "tid": -1})
            if calib is not None: zc, R = calib.apply("lidar", cls, zc, R)
            lid_meas.append((zc, R, cls))
        if meas_log is not None:
            for e in meas_log[n0:]: e["k"] = k
        # ---- GPS / link
        if np.isfinite(gx[k]): ue_last = np.array([gx[k], gy[k]]); gps_ok = 1.0
        else: gps_ok = 0.0
        link = LOSLink(tuple(tx), (ue_last[0], ue_last[1], cfg.ue_z))
        out = {"cam": trk["cam"].step(t[k], camera=cam_meas), "rad": trk["rad"].step(t[k], radar=rad_meas),
               "lid": trk["lid"].step(t[k], lidar=lid_meas), "fus": trk["fus"].step(t[k], camera=cam_meas, radar=rad_meas, lidar=lid_meas)}
        down = {"cam": cam_down or cam_ok == 0.0, "rad": rad_down, "lid": lid_down, "fus": False}
        feats = {}
        for v in VARIANTS:
            vec = np.zeros(len(GEOM_FEATS)) if down[v] else _geom_features(out[v], link, t[k])      # an unhealthy / failed sensor contributes nothing
            feats.update({f"{v}_{name}": val for name, val in zip(GEOM_FEATS, vec)})
        pv = np.zeros(19) if (cam_down or cam_ok == 0.0) else pixel_feature_vector(pix)
        feats.update({f"pix_{i}": v for i, v in enumerate(pv)})
        feats["diag_contrast"] = contrast; feats["diag_sharp"] = float(min(cv2.Laplacian(small, cv2.CV_32F).var() / 400.0, 3.0))   # diagnostics only, NOT model inputs
        feats["cam_ok"] = cam_ok; feats["rad_ok"] = float(not rad_down); feats["lid_ok"] = float(not lid_down)
        feats["gps_y"] = float(ue_last[1] / 8.0); feats["gps_ok"] = gps_ok
        rows.append({"seq": seed, "k": k, "t": t[k], "blocked": int(blocked[k]), "power": power[k], **feats})
        if return_diagnostics:
            truth = [(a.pos(t[k]), a.kind) for a in scene["actors"] if a.active(t[k])]
            for v in VARIANTS:
                for tr in out[v]:
                    if truth:
                        d = min(np.linalg.norm(tr.x[:2] - p) for p, _ in truth)
                        if 3 < tr.x[0] < 40: diag["gt_err"][v].append(d)
                for p_, _k in truth:                      # per true object: best-matching track error and number of tracks (duplicates)
                    if 5 < p_[0] < 35 and not down[v]:
                        near = [float(np.linalg.norm(tr.x[:2] - p_)) for tr in out[v]]; near = [e for e in near if e < 2.5]
                        diag["tracks_per_object"][v].append(len(near))
                        if near: diag["best_err"][v].append(min(near))
            for (zc, _, _, cls_) in cam_meas:
                if lid_meas and truth:
                    ld = min(np.linalg.norm(zc - m[0]) for m in lid_meas)
                    gd = min(np.linalg.norm(zc - p) for p, _ in truth)
                    diag["lidar_oracle"].append((float(np.linalg.norm(zc - tx_xy)), ld, gd))
    df = pd.DataFrame(rows)
    # causal power features
    p = df["power"].to_numpy(); roll_max = pd.Series(p).rolling(20, min_periods=1).max().to_numpy()
    df["pow_level"] = (p + 60.0) / 20.0; df["pow_d1"] = np.r_[0, np.diff(p)] / 5.0
    df["pow_mean5"] = (pd.Series(p).rolling(5, min_periods=1).mean().to_numpy() + 60.0) / 20.0
    df["pow_std5"] = pd.Series(p).rolling(5, min_periods=2).std().fillna(0).to_numpy() / 3.0; df["pow_drop"] = (roll_max - p) / 20.0
    ts = pd.to_datetime(df["t"], unit="s", utc=True)
    for h in HORIZONS:
        df[f"y_{h:g}"] = future_event_labels(ts, df["blocked"], h).to_numpy()
    df.attrs["camera"] = camera; df.attrs["weather"] = weather
    return (df, diag) if return_diagnostics else df
