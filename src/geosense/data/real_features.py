"""Phase 5 & 6: Real-data causal feature engineering, normalization, and leakage-free splitting."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .labels import future_event_labels
from ..checkpointing import atomic_write_json

REAL_HORIZONS = (0.5, 1.0, 2.0)
REAL_HORIZON_COLS = ("y_0.5", "y_1", "y_2")

POWER_FEATS = [
    "pwr_max",
    "pwr_mean",
    "pwr_std",
    "pwr_min",
    "pwr_sum",
    "pwr_top3_mean",
    "pwr_best_beam",
    "pwr_entropy",
    "pow_d1",
    "pow_mean5",
    "pow_std5",
    "pow_drop5",
    "pow_drop20",
    "pow_ratio20",
]

GPS_FEATS = [
    "gps_dx_m",
    "gps_dy_m",
    "gps_dist_m",
    "gps_vx",
    "gps_vy",
    "gps_speed",
]

LIDAR_FEATS = [
    "lid_n_valid",
    "lid_min_range",
    "lid_p10_range",
    "lid_med_range",
    "lid_scr_n_valid",
    "lid_scr_min_range",
    "lid_scr_med_range",
    "lid_scr_angle_mean",
    "lid_scr_angle_std",
    "lid_scr_n_clusters",
    "lid_scr_closest_cluster_range",
]

VISION_FEATS = [
    "vis_contrast",
    "vis_sharpness",
    "vis_brightness",
    "vis_flow_center",
    "vis_flow_edge",
    "vis_flow_u",
    "vis_flow_v",
    "yolo_n_det",
    "yolo_person_cnt",
    "yolo_veh_cnt",
    "yolo_max_conf",
    "yolo_max_area",
    "yolo_max_h",
    "yolo_center_occ",
    "yolo_center_conf",
    "yolo_center_area",
    "yolo_center_h",
    "yolo_min_cdist",
    "trk_n_active",
    "trk_center_vx",
    "trk_center_vy",
    "trk_center_closing",
]

# Leakage-free scenario-level splits (scenario22 excluded as duplicate of scenario21)
SPLITS_ALL_SENSOR = {
    "train": (17, 18, 19, 25, 26, 29),
    "val": (20, 28),
    "test": (21, 24, 27),
}

SPLITS_MULTIMODAL = {
    "train": (17, 25),
    "val": (20, 28),
    "test": (21, 24),
}


def enrich_episode_causal_features(df_ep: pd.DataFrame, horizons=REAL_HORIZONS) -> pd.DataFrame:
    """Compute causal power, GPS kinematics, and future blockage labels for ONE contiguous episode."""
    g = df_ep.sort_values("sample_index", kind="stable").reset_index(drop=True)
    # Power temporal features (causal: rolling backward only)
    pmax = pd.to_numeric(g["pwr_max"], errors="coerce")
    valid_p = g["pwr_valid"].to_numpy(float) > 0.5
    # Strictly causal cleaning: forward-fill only (never bfill from future frames)
    p_causal = pmax.where(valid_p).ffill()
    p_clean = p_causal.fillna(0.0)
    rmax5 = p_causal.rolling(5, min_periods=1).max().fillna(0.0)
    rmax20 = p_causal.rolling(20, min_periods=1).max().fillna(0.0)
    rmean5 = p_causal.rolling(5, min_periods=1).mean().fillna(0.0)
    rstd5 = p_causal.rolling(5, min_periods=2).std().fillna(0.0)
    d1 = p_causal.diff().fillna(0.0)

    g["pow_d1"] = d1.to_numpy(np.float32)
    g["pow_mean5"] = rmean5.to_numpy(np.float32)
    g["pow_std5"] = rstd5.to_numpy(np.float32)
    g["pow_drop5"] = (rmax5 - p_clean).to_numpy(np.float32)
    g["pow_drop20"] = (rmax20 - p_clean).to_numpy(np.float32)
    g["pow_ratio20"] = (p_clean / np.maximum(rmax20, 1e-6)).to_numpy(np.float32)

    # Zero out power features where pwr_valid == 0
    for c in POWER_FEATS:
        g.loc[~valid_p, c] = 0.0

    # Causal GPS velocity
    t = g["t_sec"].to_numpy(float)
    dt = np.r_[np.nan, np.diff(t)]
    dt_ok = np.isfinite(dt) & (dt > 1e-3)
    dx = g["gps_dx_m"].to_numpy(float)
    dy = g["gps_dy_m"].to_numpy(float)
    gps_ok = g["gps_ok"].to_numpy(float) > 0.5
    vx = np.zeros(len(g), dtype=np.float32)
    vy = np.zeros(len(g), dtype=np.float32)
    valid_vel = dt_ok & gps_ok & np.r_[False, gps_ok[:-1]]
    vx[valid_vel] = np.clip((dx[valid_vel] - np.roll(dx, 1)[valid_vel]) / dt[valid_vel], -50.0, 50.0)
    vy[valid_vel] = np.clip((dy[valid_vel] - np.roll(dy, 1)[valid_vel]) / dt[valid_vel], -50.0, 50.0)
    g["gps_vx"] = vx
    g["gps_vy"] = vy
    g["gps_speed"] = np.hypot(vx, vy).astype(np.float32)

    # Future labels (if timestamps exist)
    if bool(g["has_timestamp"].iloc[0]) and np.isfinite(t).all():
        ts = pd.to_datetime(t, unit="s", utc=True)
        for h in horizons:
            g[f"y_{h:g}"] = future_event_labels(ts, g["blocked"], h).to_numpy(np.float32)
    else:
        for h in horizons:
            g[f"y_{h:g}"] = np.nan
    return g


def build_processed_scenario(
    scenario_id: int,
    interim_dir: str | Path = "data/interim/real_data",
    vision_dir: str | Path = "data/features/real_data",
    out_dir: str | Path = "data/processed/real_data",
    force: bool = False,
) -> list[pd.DataFrame]:
    """Load interim scenario + optional vision features, compute causal features & labels per episode, save."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ep_file = out_path / f"scenario{scenario_id}_episodes.pkl"
    if ep_file.exists() and not force:
        return pd.read_pickle(ep_file)

    df = pd.read_pickle(Path(interim_dir) / f"scenario{scenario_id}.pkl")
    vis_file = Path(vision_dir) / f"vision_s{scenario_id}.pkl"
    if vis_file.exists():
        vis_df = pd.read_pickle(vis_file)
        assert len(vis_df) == len(df), f"Vision/interim length mismatch for s{scenario_id}"
        for col in vis_df.columns:
            if col not in ("scenario_id", "sample_index"):
                df[col] = vis_df[col].to_numpy()
    else:
        df["cam_ok"] = 0.0
        for col in VISION_FEATS:
            df[col] = 0.0

    # Integer seq identifier for trainer.build_arrays
    ep_codes, _ = pd.factorize(df["episode_id"], sort=False)
    df["seq"] = scenario_id * 1000 + ep_codes

    episodes = []
    for _, grp in df.groupby("episode_id", sort=False):
        ep_df = enrich_episode_causal_features(grp)
        # Drop rows with missing labels only at tail/gaps? No: keep sequence contiguous for rolling/windowing,
        # trainer.build_arrays skips blocked_now != 0 or all-NaN targets; convert NaN blocked -> -1 for safe window indexing
        ep_df["blocked_raw"] = ep_df["blocked"]
        ep_df["blocked"] = ep_df["blocked"].fillna(-1).astype(int)
        episodes.append(ep_df)

    pd.to_pickle(episodes, ep_file)
    return episodes


def fit_norm_stats(train_episodes: list[pd.DataFrame], feat_groups: dict[str, list[str]], avail_map: dict[str, str]) -> dict:
    """Compute training-only mean/std for each feature, considering only rows where the modality is available."""
    df_tr = pd.concat(train_episodes, ignore_index=True)
    stats = {}
    for mod, cols in feat_groups.items():
        av_col = avail_map.get(mod)
        mask = (df_tr[av_col].to_numpy(float) > 0.5) if av_col else np.ones(len(df_tr), dtype=bool)
        for c in cols:
            vals = pd.to_numeric(df_tr.loc[mask, c], errors="coerce").to_numpy(float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                mean, std = 0.0, 1.0
            else:
                mean = float(np.mean(vals))
                std = float(np.std(vals))
                if std < 1e-6:
                    std = 1.0
            stats[c] = {"mean": mean, "std": std}
    return stats


def apply_norm_stats(episodes: list[pd.DataFrame], stats: dict, feat_groups: dict[str, list[str]], avail_map: dict[str, str]) -> list[pd.DataFrame]:
    """Normalize episodes using training-only stats; keep unavailable modalities at 0.0."""
    out = []
    for ep in episodes:
        g = ep.copy()
        for mod, cols in feat_groups.items():
            av_col = avail_map.get(mod)
            av_mask = (g[av_col].to_numpy(float) > 0.5) if av_col else np.ones(len(g), dtype=bool)
            for c in cols:
                s = stats.get(c, {"mean": 0.0, "std": 1.0})
                arr = np.nan_to_num(pd.to_numeric(g[c], errors="coerce").to_numpy(np.float32), nan=s["mean"])
                normed = np.where(av_mask, np.clip((arr - s["mean"]) / s["std"], -10.0, 10.0), 0.0).astype(np.float32)
                g[c] = normed
        out.append(g)
    return out
