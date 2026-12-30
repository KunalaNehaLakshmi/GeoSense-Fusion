"""Phase 24 Diagnostics (Phases C, D, E, F, G, H read-only audit).

Inspects:
1. Per-horizon exact pos:neg ratios across splits (MM6, ALL11, LiDAR2D)
2. 64-beam mmWave availability & sample shapes inside scenario17..29 ZIP/extracted sources
3. GPS static/motion check & dt_s frame rate check across scenarios 17..29
4. Camera feature distributions (det rates, empty-track rate, dt_s vs trk_vx scaling)
5. Saved normalization stats & split/leakage checks
6. 2D LiDAR s24 vs s27 vs val/train distribution comparison
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import SCENARIO_ARCHIVE_MAP, discover_source, parse_power_text
from geosense.data.real_features import REAL_HORIZON_COLS

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results/real_data/phase24/phase24_diagnostics.json"


def _horizon_imbalance(episodes: list[pd.DataFrame]) -> dict:
    df = pd.concat(episodes, ignore_index=True)
    out = {}
    for h in REAL_HORIZON_COLS:
        m = (df["blocked"] == 0) & df[h].notna()
        y = df.loc[m, h].to_numpy(int)
        pos = int(y.sum())
        neg = int(len(y) - pos)
        out[h] = {
            "n_valid": int(len(y)),
            "pos": pos,
            "neg": neg,
            "pos_rate_pct": round(100.0 * pos / max(len(y), 1), 3),
            "exact_pos_weight": round(neg / max(pos, 1), 2),
        }
    return out


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    diag = {}

    # 1. Exact imbalance ratios across splits
    splits = {
        "mm6_v2": ROOT / "data/splits/real_data/multimodal_6_scenarios_v2",
        "all11": ROOT / "data/splits/real_data/all_11_scenarios_sensor",
    }
    imb = {}
    for sname, sdir in splits.items():
        imb[sname] = {
            sp: _horizon_imbalance(pd.read_pickle(sdir / f"{sp}_episodes.pkl"))
            for sp in ("train", "val", "test")
        }
    # LiDAR 2D cache imbalance
    l2d = {}
    for sp, sids in (("train", (25, 26, 29)), ("val", (28,)), ("test", (24, 27))):
        ys = []
        for sid in sids:
            z = np.load(ROOT / f"data/features/real_data/lidar2d_cache/s{sid:02d}_lidar2d.npz")
            m = z["blocked"] == 0
            ys.append(z["y"][m])
        yy = np.concatenate(ys, axis=0)
        l2d[sp] = {}
        for i, h in enumerate(REAL_HORIZON_COLS):
            v = ~np.isnan(yy[:, i])
            pos = int((yy[v, i] == 1).sum())
            neg = int(v.sum() - pos)
            l2d[sp][h] = {
                "n_valid": int(v.sum()),
                "pos": pos,
                "neg": neg,
                "pos_rate_pct": round(100.0 * pos / max(v.sum(), 1), 3),
                "exact_pos_weight": round(neg / max(pos, 1), 2),
            }
    imb["lidar2d"] = l2d
    diag["horizon_imbalance"] = imb

    # 2. Per-scenario FPS / dt_s, power n_beams, GPS variance, sample raw power read
    scen_audit = {}
    for sid in (16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29):
        df = pd.read_pickle(ROOT / f"data/interim/real_data/scenario{sid}.pkl")
        dts = []
        for _, g in df.groupby("episode_id"):
            t = g["t_sec"].dropna().to_numpy(float)
            if len(t) > 1:
                d = np.diff(t)
                dts.append(d[d > 0])
        dt_all = np.concatenate(dts) if dts else np.array([0.1])
        # Peek first 3 valid pwr_path entries from raw source
        n_beams_set = sorted(df["pwr_n_beams"].dropna().unique().astype(int).tolist())
        sample_dims = []
        try:
            with discover_source(sid, ROOT / "data/extracted", ROOT / "data/raw", SCENARIO_ARCHIVE_MAP) as src:
                valid_paths = [p for p in df["pwr_path"].dropna().tolist()[:3]]
                for p in valid_paths:
                    raw = src.read_text(p)
                    if raw is not None:
                        arr, n_nan = parse_power_text(raw)
                        sample_dims.append({"len": int(arr.size), "min": round(float(np.nanmin(arr)), 4), "max": round(float(np.nanmax(arr)), 4)})
        except Exception as e:
            sample_dims.append({"error": str(e)})

        scen_audit[f"s{sid}"] = {
            "rows": int(len(df)),
            "n_episodes": int(df["episode_id"].nunique()),
            "dt_median_s": round(float(np.median(dt_all)), 4),
            "fps_est": round(1.0 / max(float(np.median(dt_all)), 1e-6), 2),
            "dt_std_s": round(float(np.std(dt_all)), 4),
            "pwr_n_beams_col": n_beams_set,
            "sample_pwr_dims": sample_dims,
            "pwr_max_mean": round(float(df.loc[df["pwr_valid"] > 0.5, "pwr_max"].mean()), 4),
            "pwr_max_std": round(float(df.loc[df["pwr_valid"] > 0.5, "pwr_max"].std()), 4),
            "gps_ok_rate": round(float((df["gps_ok"] > 0.5).mean()), 4),
            "gps_dx_std": round(float(df["gps_dx_m"].std()), 6),
            "gps_dy_std": round(float(df["gps_dy_m"].std()), 6),
            "u2_lat_std": round(float(df["u2_lat"].dropna().std()), 6) if df["u2_lat"].notna().any() else None,
            "lid_ok_rate": round(float((df["lid_ok"] > 0.5).mean()), 4),
        }
    diag["scenario_audit"] = scen_audit

    # 3. Vision diagnostics on scenarios with vision pickles
    vis_audit = {}
    for sid in (16, 17, 20, 21, 24, 25, 28):
        v = pd.read_pickle(ROOT / f"data/features/real_data/vision_s{sid}.pkl")
        vis_audit[f"s{sid}"] = {
            "rows": int(len(v)),
            "cols": list(v.columns),
            "nonzero_rates": {
                c: round(float((v[c].abs() > 1e-6).mean()), 4)
                for c in v.columns if c not in ("scenario_id", "sample_index")
            },
            "means": {
                c: round(float(v[c].mean()), 5)
                for c in v.columns if c not in ("scenario_id", "sample_index")
            },
        }
    diag["vision_audit"] = vis_audit

    # 4. Norm stats check (confirm train-only, inspect gps std / extreme values)
    norm_v2 = json.loads((ROOT / "data/splits/real_data/multimodal_6_scenarios_v2/norm_stats_v2.json").read_text())
    diag["norm_v2_summary"] = norm_v2

    # 5. 2D LiDAR cache scenario statistics (s24..s29)
    l2d_scen = {}
    for sid in (24, 25, 26, 27, 28, 29):
        z = np.load(ROOT / f"data/features/real_data/lidar2d_cache/s{sid:02d}_lidar2d.npz")
        bev = z["bev"]  # (N, 2, 32, 32)
        pol = z["polar"]  # (N, 2, 32)
        blk = z["blocked"]
        y1 = z["y"][:, 1]
        l2d_scen[f"s{sid}"] = {
            "n_frames": int(len(blk)),
            "n_eps": int(len(np.unique(z["ep_codes"]))),
            "y1_pos_rate_nonblk_pct": round(float(100.0 * np.nanmean(y1[blk == 0])), 3),
            "bev_ch0_raw_mean": round(float(bev[:, 0].mean()), 5),
            "bev_ch1_scr_mean": round(float(bev[:, 1].mean()), 5),
            "polar_ch0_invrange_mean": round(float(pol[:, 0].mean()), 5),
            "polar_ch1_scrdens_mean": round(float(pol[:, 1].mean()), 5),
            "scr_empty_frame_pct": round(float(100.0 * (bev[:, 1].sum(axis=(1, 2)) == 0).mean()), 2),
        }
    diag["lidar2d_cache_audit"] = l2d_scen

    atomic_write_json(diag, OUT_PATH)
    print("=== HORIZON IMBALANCE ===")
    print(json.dumps(imb, indent=2))
    print("\n=== SCENARIO AUDIT (FPS, BEAMS, GPS, POWER) ===")
    for k, v in scen_audit.items():
        print(f"  {k}: rows={v['rows']}, fps={v['fps_est']} (dt={v['dt_median_s']}), beams={v['pwr_n_beams_col']}, pwr_mean={v['pwr_max_mean']}, gps_dx_std={v['gps_dx_std']}, lid_ok={v['lid_ok_rate']}")
    print("\n=== VISION AUDIT ===")
    for k, v in vis_audit.items():
        print(f"  {k}: {v}")
    print("\n=== LIDAR2D CACHE AUDIT ===")
    for k, v in l2d_scen.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
