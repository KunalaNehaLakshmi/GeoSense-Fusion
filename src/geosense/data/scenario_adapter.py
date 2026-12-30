"""Adapter: a *real* camera-based scenario folder (e.g. a DeepSense6G blockage scenario) -> the SAME per-frame
feature table the synthetic pipeline produces, so every downstream model / evaluation / handoff stage runs unchanged.

STATUS: structurally tested on a scenario folder fabricated from the simulator (tests/test_scenario_adapter.py).
NOT yet run on genuine DeepSense6G files - they require registration and I could not download them. Column names,
units, calibration and the blockage definition MUST be mapped in `ScenarioConfig` after inspecting the real CSV
(`scripts/audit_scenario.py`).  Modalities that the scenario does not ship (radar / LiDAR) are emitted as zero
features, and the training code treats them as missing via availability masks.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
from ..geometry.camera_model import CameraModel, intrinsics
from ..geometry.los import LOSLink
from ..geometry.world_tracker import WorldTracker
from ..perception.optical_flow import dense_optical_flow
from ..perception.tracking import DeepSORTTracker
from ..data.labels import future_event_labels
from ..processing.calibration import ClassVoter
from ..processing.sequence import (CAM_HEALTH_CONTRAST, GEOM_FEATS, HORIZONS, VARIANTS, _geom_features, camera_measurements, pixel_feature_vector)


@dataclass
class ScenarioConfig:
    root: str
    csv: str = "scenario.csv"
    image_col: str = "unit1_rgb"
    power_col: str | None = "unit1_pwr_60ghz"             # received power per frame (scalar column) - map after inspecting the CSV
    gps_cols: tuple | None = ("ue_x", "ue_y")              # UE position already in a local metric frame; or convert with `latlon_origin`
    latlon_cols: tuple | None = None                       # (lat_col, lon_col) -> converted to metres relative to latlon_origin
    latlon_origin: tuple | None = None                     # (lat0, lon0, heading_deg) of the base station; x = along heading
    blockage_col: str | None = None                        # explicit 0/1 blockage label if the scenario provides one
    blockage_power_drop_db: float = 10.0                   # else: blocked = power < rolling-max(window) - drop
    blockage_window: int = 30
    fps: float = 10.0
    camera_K: tuple = (300.0, 300.0, 240.0, 135.0)         # fx, fy, cx, cy for the *processing* resolution
    camera_pos: tuple = (0.0, 0.0, 2.4)
    camera_yaw_pitch_deg: tuple = (0.0, 6.0)
    process_size: tuple = (480, 270)
    tx: tuple = (0.0, 0.0, 2.0)
    ue_z: float = 1.2
    default_ue_xy: tuple = (30.0, 0.0)


def latlon_to_local(lat, lon, lat0, lon0, heading_deg):
    """Equirectangular approximation (fine for < 1 km): x along `heading_deg` (clockwise from north), y to its left."""
    R = 6_371_000.0; n = np.deg2rad(np.asarray(lat) - lat0) * R; e = np.deg2rad(np.asarray(lon) - lon0) * R * np.cos(np.deg2rad(lat0))
    h = np.deg2rad(heading_deg); return n * np.cos(h) + e * np.sin(h), n * np.sin(h) - e * np.cos(h)


def blockage_from_power(power, drop_db=10.0, window=30):
    """Heuristic link-state label: power more than `drop_db` below its recent maximum. Replace by the dataset's own
    label when available - this heuristic is a stand-in, and it will mislabel slow fades."""
    p = pd.Series(np.asarray(power, float)); return (p < p.rolling(window, min_periods=1).max() - drop_db).astype(int).to_numpy()


def process_scenario(cfg: ScenarioConfig, detector, max_frames=None, seq_id=0, class_model=None, calib=None):
    """class_model / calib: artefacts from processing.calibration (fit them on a labelled or surveyed calibration run of the real scene)."""
    import cv2
    root = Path(cfg.root); df0 = pd.read_csv(root / cfg.csv)
    if max_frames: df0 = df0.iloc[:max_frames]
    n = len(df0); t = np.arange(n) / cfg.fps
    fx, fy, cx, cy = cfg.camera_K
    cam = CameraModel.from_lookat(cfg.camera_pos, *cfg.camera_yaw_pitch_deg, K=intrinsics(fx, fy, cx, cy), image_size=cfg.process_size)
    if cfg.latlon_cols:
        gx, gy = latlon_to_local(df0[cfg.latlon_cols[0]], df0[cfg.latlon_cols[1]], *cfg.latlon_origin)
    elif cfg.gps_cols:
        gx, gy = df0[cfg.gps_cols[0]].to_numpy(float), df0[cfg.gps_cols[1]].to_numpy(float)
    else:
        gx = gy = np.full(n, np.nan)
    power = df0[cfg.power_col].to_numpy(float) if cfg.power_col else np.full(n, np.nan)
    blocked = (df0[cfg.blockage_col].to_numpy(int) if cfg.blockage_col else blockage_from_power(power, cfg.blockage_power_drop_db, cfg.blockage_window))
    tracker = DeepSORTTracker(max_age=20, min_hits=3); world = WorldTracker(); voter = ClassVoter(); ue_last = np.array(cfg.default_ue_xy, float)
    rows = []; prev_gray = None
    for k in range(n):
        img = cv2.imread(str(root / df0[cfg.image_col].iloc[k]))
        if img is None: raise FileNotFoundError(root / df0[cfg.image_col].iloc[k])
        img = cv2.resize(img, cfg.process_size)
        if k < 25 and hasattr(detector, "warm_up"): detector.warm_up(img)
        dets = detector.predict(img) if k >= 8 else []
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (cfg.process_size[0] // 2, cfg.process_size[1] // 2))
        flow = dense_optical_flow(prev_gray, small) if prev_gray is not None else None; prev_gray = small
        cam_meas, pix = camera_measurements(tracker.update(dets), flow, cam, voter, class_model, calib)
        contrast = float(small.std() / 64.0); cam_ok = float(contrast >= CAM_HEALTH_CONTRAST)
        if np.isfinite(gx[k]) and np.isfinite(gy[k]): ue_last = np.array([gx[k], gy[k]]); gps_ok = 1.0
        else: gps_ok = 0.0
        link = LOSLink(tuple(cfg.tx), (ue_last[0], ue_last[1], cfg.ue_z))
        tracks_cam = world.step(t[k], camera=cam_meas)
        vec = _geom_features(tracks_cam, link, t[k]) if cam_ok else np.zeros(len(GEOM_FEATS)); feats = {}
        for v in VARIANTS:       # only the camera exists here: cam == fus; radar / lidar are absent -> zeros
            src = vec if v in ("cam", "fus") else np.zeros(len(GEOM_FEATS))
            feats.update({f"{v}_{nm}": val for nm, val in zip(GEOM_FEATS, src)})
        feats.update({f"pix_{i}": v for i, v in enumerate(pixel_feature_vector(pix))})
        feats["diag_contrast"] = contrast; feats["diag_sharp"] = float(min(cv2.Laplacian(small, cv2.CV_32F).var() / 400.0, 3.0))
        feats["cam_ok"] = cam_ok; feats["rad_ok"] = 0.0; feats["lid_ok"] = 0.0           # this scenario ships no radar / LiDAR -> unavailable
        feats["gps_y"] = float(ue_last[1] / 8.0); feats["gps_ok"] = gps_ok
        rows.append({"seq": seq_id, "k": k, "t": t[k], "blocked": int(blocked[k]), "power": power[k], **feats})
    df = pd.DataFrame(rows); p = df["power"].to_numpy()
    if np.isfinite(p).any():
        pp = np.nan_to_num(p, nan=np.nanmedian(p)); roll_max = pd.Series(pp).rolling(20, min_periods=1).max().to_numpy()
        df["pow_level"] = (pp + 60.0) / 20.0; df["pow_d1"] = np.r_[0, np.diff(pp)] / 5.0; df["pow_mean5"] = (pd.Series(pp).rolling(5, min_periods=1).mean().to_numpy() + 60.0) / 20.0
        df["pow_std5"] = pd.Series(pp).rolling(5, min_periods=2).std().fillna(0).to_numpy() / 3.0; df["pow_drop"] = (roll_max - pp) / 20.0
    else:
        for c in ("pow_level", "pow_d1", "pow_mean5", "pow_std5", "pow_drop"): df[c] = 0.0
    ts = pd.to_datetime(df["t"], unit="s", utc=True)
    for h in HORIZONS: df[f"y_{h:g}"] = future_event_labels(ts, df["blocked"], h).to_numpy()
    return df
