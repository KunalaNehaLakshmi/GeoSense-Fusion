"""Verify domain shift vs sensor capability on cached s31-34 Radar & 3D LiDAR (disjoint episodes vs cross-scenario)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.models.sensor_encoders import Radar2DCNNEncoder, SensorTemporalPredictor, VoxelBEVCNNEncoder
from scripts.run_radar_and_lidar3d_pipeline import CACHE_DIR, T_SEQ, train_eval_aux_model


def load_ep_splits(sids=(31, 32, 33, 34)):
    tr_r, va_r, te_r = [], [], []
    tr_l, va_l, te_l = [], [], []
    tr_y, va_y, te_y = [], [], []
    tr_b, va_b, te_b = [], [], []
    stats = {}
    for sid in sids:
        z = np.load(CACHE_DIR / f"s{sid:02d}_cache.npz")
        ep = z["ep_codes"]
        eps = np.unique(ep)
        n_ep = len(eps)
        n_te = max(2, round(n_ep * 0.2))
        n_va = max(1, round((n_ep - n_te) * 0.2))
        te_set = set(eps[-n_te:])
        va_set = set(eps[-(n_te + n_va) : -n_te])

        gok = z["gps_ok"] > 0.5
        d = z["gps_dist"][gok]
        stats[f"s{sid}"] = {
            "n_ep": int(n_ep),
            "dist_mean_m": round(float(np.mean(d)), 2),
            "dist_std_m": round(float(np.std(d)), 2),
            "beam_unique": int(len(np.unique(z["beam_index"]))),
        }

        dx, dy, dist = z["gps_dx"], z["gps_dy"], z["gps_dist"]
        beam = np.clip((z["beam_index"] * 8) // 64, 0, 7)

        for c in eps:
            idx = np.flatnonzero(ep == c)
            if len(idx) < T_SEQ:
                continue
            wr = np.transpose(sliding_window_view(z["rd_maps"][idx], T_SEQ, axis=0), [0, 4, 1, 2, 3])
            wl = np.transpose(sliding_window_view(z["lid_bevs"][idx], T_SEQ, axis=0), [0, 4, 1, 2, 3])
            end = idx[T_SEQ - 1 :]
            ok = gok[end]
            if not ok.any():
                continue
            tgt = np.stack([dx[end][ok] / 40.0, dy[end][ok] / 40.0, dist[end][ok] / 40.0], axis=1).astype(np.float32)
            bm = beam[end][ok].astype(np.int64)
            if c in te_set:
                te_r.append(wr[ok]); te_l.append(wl[ok]); te_y.append(tgt); te_b.append(bm)
            elif c in va_set:
                va_r.append(wr[ok]); va_l.append(wl[ok]); va_y.append(tgt); va_b.append(bm)
            else:
                tr_r.append(wr[ok]); tr_l.append(wl[ok]); tr_y.append(tgt); tr_b.append(bm)

    return {
        "stats": stats,
        "rad": (np.concatenate(tr_r), np.concatenate(va_r), np.concatenate(te_r)),
        "lid": (np.concatenate(tr_l), np.concatenate(va_l), np.concatenate(te_l)),
        "y_reg": (np.concatenate(tr_y), np.concatenate(va_y), np.concatenate(te_y)),
        "y_beam": (np.concatenate(tr_b), np.concatenate(va_b), np.concatenate(te_b)),
    }


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = load_ep_splits()
    print("Scenario range stats:", json.dumps(sp["stats"], indent=2))
    Xr_tr, Xr_va, Xr_te = sp["rad"]
    Xl_tr, Xl_va, Xl_te = sp["lid"]
    Yr_tr, Yr_va, Yr_te = sp["y_reg"]
    Yb_tr, Yb_va, Yb_te = sp["y_beam"]

    # Predict range_xy and beam8 on episode-grouped unseen recordings (same roadside orientations)
    r_reg, _ = train_eval_aux_model("ep_radar_cnn_gru", SensorTemporalPredictor(Radar2DCNNEncoder(2, 64), 64, 3, "gru"), Xr_tr, Yr_tr, Xr_va, Yr_va, Xr_te, Yr_te, task="reg", epochs=18, device=dev)
    l_reg, _ = train_eval_aux_model("ep_lidar3d_voxel_gru", SensorTemporalPredictor(VoxelBEVCNNEncoder(4, 64), 64, 3, "gru"), Xl_tr, Yr_tr, Xl_va, Yr_va, Xl_te, Yr_te, task="reg", epochs=18, device=dev)
    r_bm, _ = train_eval_aux_model("ep_radar_beam8", SensorTemporalPredictor(Radar2DCNNEncoder(2, 64), 64, 8, "gru"), Xr_tr, Yb_tr, Xr_va, Yb_va, Xr_te, Yb_te, task="cls", epochs=18, device=dev)
    l_bm, _ = train_eval_aux_model("ep_lidar3d_beam8", SensorTemporalPredictor(VoxelBEVCNNEncoder(4, 64), 64, 8, "gru"), Xl_tr, Yb_tr, Xl_va, Yb_va, Xl_te, Yb_te, task="cls", epochs=18, device=dev)

    out = {
        "scenario_stats": sp["stats"],
        "disjoint_episode_eval": {
            "radar_cnn_gru_range": r_reg,
            "lidar3d_voxel_gru_range": l_reg,
            "radar_cnn_gru_beam8": r_bm,
            "lidar3d_voxel_beam8": l_bm,
        },
    }
    atomic_write_json(out, "results/real_data/radar_lidar3d/episode_split_diagnostics.json")
    print(json.dumps(out["disjoint_episode_eval"], indent=2))


if __name__ == "__main__":
    main()
