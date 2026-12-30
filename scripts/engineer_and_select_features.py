"""Phase 9: Causal Multimodal Feature Engineering V2 & Validation-Only Feature Selection.

Adds physically grounded causal temporal kinematics, apparent object approach/TTI, power attenuation slopes,
and sensor-quality / sampling-cadence features strictly per episode, fits normalization on TRAIN only,
ranks all features on VALIDATION via Mutual Information + Permutation Importance, and verifies whether
selected features improve downstream validation performance before freezing.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_features import (
    GPS_FEATS,
    LIDAR_FEATS,
    POWER_FEATS,
    REAL_HORIZON_COLS,
    VISION_FEATS,
    apply_norm_stats,
    fit_norm_stats,
)
from geosense.features.selection import rank_features
from geosense.models.baselines import histogram_gradient_boosting
from sklearn.metrics import average_precision_score, roc_auc_score


OUT_DIR = Path("results/real_data/feature_engineering")
SPLIT_V2_DIR = Path("data/splits/real_data/multimodal_6_scenarios_v2")
FIG_DIR = Path("results/figures")

VISION_FEATS_EXTRA = [
    "vis_flow_consistency",
    "trk_center_ax",
    "trk_center_ay",
    "trk_center_speed",
    "yolo_center_area_rate",
    "trk_tti_norm",
]
POWER_FEATS_EXTRA = [
    "pow_d3",
    "pow_std20",
    "pow_drop_rate",
]
QUALITY_FEATS = [
    "qual_dt_s",
    "qual_dt_jitter",
    "qual_modality_count",
]


def add_causal_v2_features(ep_df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal V2 features inside a single contiguous episode."""
    g = ep_df.copy().reset_index(drop=True)
    dt = pd.Series(g["t_sec"]).diff().fillna(0.111).clip(lower=0.02, upper=2.0).to_numpy(np.float32)

    # 1. Vision V2: flow coherence, bounding acceleration, approach rate, center TTI
    flow_u = g["vis_flow_u"].to_numpy(np.float32)
    flow_v = g["vis_flow_v"].to_numpy(np.float32)
    flow_c = g["vis_flow_center"].to_numpy(np.float32)
    cam_ok = (g["cam_ok"].to_numpy(np.float32) > 0.5)
    cons = np.hypot(flow_u, flow_v) / np.maximum(flow_c, 1e-4)
    g["vis_flow_consistency"] = np.where(cam_ok, np.clip(cons, 0.0, 1.0), 0.0).astype(np.float32)

    vx = pd.Series(g["trk_center_vx"]).to_numpy(np.float32)
    vy = pd.Series(g["trk_center_vy"]).to_numpy(np.float32)
    ax = np.r_[0.0, np.diff(vx)] / dt
    ay = np.r_[0.0, np.diff(vy)] / dt
    g["trk_center_ax"] = np.where(cam_ok, np.clip(ax, -5.0, 5.0), 0.0).astype(np.float32)
    g["trk_center_ay"] = np.where(cam_ok, np.clip(ay, -5.0, 5.0), 0.0).astype(np.float32)
    g["trk_center_speed"] = np.where(cam_ok, np.hypot(vx, vy), 0.0).astype(np.float32)

    c_area = pd.Series(g["yolo_center_area"])
    area_rate = (c_area.diff().fillna(0.0).to_numpy(np.float32)) / dt
    g["yolo_center_area_rate"] = np.where(cam_ok, np.clip(area_rate, -2.0, 2.0), 0.0).astype(np.float32)

    # Normalized approaching urgency: closing speed divided by center distance
    c_close = np.maximum(g["trk_center_closing"].to_numpy(np.float32), 0.0)
    c_dist = np.maximum(g["yolo_min_cdist"].to_numpy(np.float32), 0.02)
    g["trk_tti_norm"] = np.where(cam_ok & (c_close > 1e-4), np.clip(c_close / c_dist, 0.0, 5.0), 0.0).astype(np.float32)

    # 2. Power V2: strictly causal forward-fill only (no bfill from future frames)
    pwr_ok = (g["pwr_valid"].to_numpy(np.float32) > 0.5)
    pmax = pd.Series(g["pwr_max"]).where(pwr_ok).ffill()
    g["pow_d3"] = np.where(pwr_ok, pmax.diff(3).fillna(0.0).to_numpy(np.float32), 0.0).astype(np.float32)
    g["pow_std20"] = np.where(pwr_ok, pmax.rolling(20, min_periods=2).std().fillna(0.0).to_numpy(np.float32), 0.0).astype(np.float32)
    g["pow_drop_rate"] = np.where(pwr_ok, np.clip(g["pow_d1"].to_numpy(np.float32) / dt, -50.0, 50.0), 0.0).astype(np.float32)

    # 3. Sensor Quality & Cadence features
    med_dt = float(np.median(dt))
    g["qual_dt_s"] = dt.astype(np.float32)
    g["qual_dt_jitter"] = np.abs(dt - med_dt).astype(np.float32)
    g["qual_modality_count"] = (
        g["cam_ok"].to_numpy(np.float32)
        + g["pwr_valid"].to_numpy(np.float32)
        + g["gps_ok"].to_numpy(np.float32)
        + g["lid_ok"].to_numpy(np.float32)
    ).astype(np.float32)
    return g


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_V2_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load raw unnormalized episodes (from data/processed/real_data/) to fit V2 norm on TRAIN ONLY
    s_eps = {sid: pd.read_pickle(f"data/processed/real_data/scenario{sid}_episodes.pkl") for sid in (17, 20, 21, 24, 25, 28)}
    tr_raw = [add_causal_v2_features(ep) for sid in (17, 25) for ep in s_eps[sid]]
    va_raw = [add_causal_v2_features(ep) for sid in (20, 28) for ep in s_eps[sid]]
    te_raw = [add_causal_v2_features(ep) for sid in (21, 24) for ep in s_eps[sid]]

    vision_v2 = VISION_FEATS + VISION_FEATS_EXTRA
    power_v2 = POWER_FEATS + POWER_FEATS_EXTRA
    feat_groups_v1 = {"power": POWER_FEATS, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "vision": VISION_FEATS}
    feat_groups_v2 = {"power": power_v2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "vision": vision_v2, "quality": QUALITY_FEATS}
    avail_map_v1 = {"power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "vision": "cam_ok"}
    avail_map_v2 = {**avail_map_v1, "quality": None}

    stats_v2 = fit_norm_stats(tr_raw, feat_groups_v2, avail_map_v2)
    atomic_write_json(stats_v2, SPLIT_V2_DIR / "norm_stats_v2.json")

    tr_norm = apply_norm_stats(tr_raw, stats_v2, feat_groups_v2, avail_map_v2)
    va_norm = apply_norm_stats(va_raw, stats_v2, feat_groups_v2, avail_map_v2)
    te_norm = apply_norm_stats(te_raw, stats_v2, feat_groups_v2, avail_map_v2)

    pd.to_pickle(tr_norm, SPLIT_V2_DIR / "train_episodes.pkl")
    pd.to_pickle(va_norm, SPLIT_V2_DIR / "val_episodes.pkl")
    pd.to_pickle(te_norm, SPLIT_V2_DIR / "test_episodes.pkl")

    # Feature importance ranking strictly using train (MI) + val (Permutation Importance) on y_1
    df_tr = pd.concat(tr_norm, ignore_index=True)
    df_va = pd.concat(va_norm, ignore_index=True)
    mtr = (df_tr["blocked"] == 0) & df_tr["y_1"].notna()
    mva = (df_va["blocked"] == 0) & df_va["y_1"].notna()

    v1_cols = POWER_FEATS + GPS_FEATS + LIDAR_FEATS + VISION_FEATS
    v2_cols = power_v2 + GPS_FEATS + LIDAR_FEATS + vision_v2 + QUALITY_FEATS

    imp_df = rank_features(
        df_tr.loc[mtr, v2_cols].to_numpy(np.float32), df_tr.loc[mtr, "y_1"].to_numpy(int),
        df_va.loc[mva, v2_cols].to_numpy(np.float32), df_va.loc[mva, "y_1"].to_numpy(int),
        v2_cols,
    )
    imp_df.to_csv(OUT_DIR / "feature_importance_v2.csv", index=False)

    # Validation check: V1 features vs V2 features vs Top-30 selected on HistGB (validation-only comparison!)
    y_tr_1 = df_tr.loc[mtr, "y_1"].to_numpy(int)
    y_va_1 = df_va.loc[mva, "y_1"].to_numpy(int)
    top30 = list(imp_df["feature"].head(30))

    comp = {}
    for tag, cols in (("v1_53_feats", v1_cols), ("v2_65_feats", v2_cols), ("top30_selected", top30)):
        clf = histogram_gradient_boosting(seed=42)
        clf.fit(df_tr.loc[mtr, cols].to_numpy(np.float32), y_tr_1)
        p_va = clf.predict_proba(df_va.loc[mva, cols].to_numpy(np.float32))[:, 1]
        comp[tag] = {
            "n_feats": len(cols),
            "val_pr_auc": round(float(average_precision_score(y_va_1, p_va)), 4),
            "val_roc_auc": round(float(roc_auc_score(y_va_1, p_va)), 4),
        }

    atomic_write_json({"comparison_val_only": comp, "top15_features": imp_df.head(15).to_dict(orient="records")}, OUT_DIR / "feature_engineering_summary.json")
    print("[Validation Feature Comparison y_1]", json.dumps(comp, indent=2))
    print("\nTop 15 Features by Validation Permutation Importance:")
    print(imp_df.head(15).to_string(index=False))

    # Plot top 15 features
    top = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(top["feature"], top["val_perm_ap_drop"], xerr=top["val_perm_ap_std"], color="#4f46e5", alpha=0.85)
    ax.set_xlabel("Validation PR-AUC Drop upon Permutation")
    ax.set_title("Top-15 Engineered Features (Train=s17,s25 -> Val=s20,s28)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "feature_importance_top15.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
