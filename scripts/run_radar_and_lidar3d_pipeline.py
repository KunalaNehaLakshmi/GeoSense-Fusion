"""Phase 4.2 & Phase 5: Complete Real 3D LiDAR and 4-Antenna Radar Pipeline on Scenarios 9 & 31-34.

Trains and evaluates multiple real architectures on held-out unseen scenario s32 (val=s34, train=s31+s33)
using ONLY genuine GPS localization (dx_m, dy_m, range_m) and mmWave beam-sector / power measurements.
Explicitly documents that s09 and s31-34 have NO blockage labels (no fabricated blockage labels).
"""
from __future__ import annotations
import io, json, sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.adapters import parse_ascii_ply_bytes
from geosense.data.real_dataset import discover_source
from geosense.models.sensor_encoders import (
    DGCNNEncoder,
    LiDARPointEncoder,
    PointNetPlusPlusEncoder,
    PointTransformerEncoder,
    Radar2DCNNEncoder,
    RadarEncoder,
    RadarTransformerEncoder,
    SensorTemporalPredictor,
    VoxelBEVCNNEncoder,
)
from geosense.sensors.lidar import (
    cluster_points,
    filter_points,
    remove_statistical_outliers,
    segment_ground_ransac,
    voxel_bev_tensor,
    voxel_downsample,
)
from geosense.sensors.radar import extract_radar_features_and_map

CACHE_DIR = Path("data/features/real_data/radar_lidar3d")
OUT_DIR = Path("results/real_data/radar_lidar3d")
FIG_DIR = Path("results/figures")
T_SEQ = 8


def _fast_parse_ply_bytes(raw: bytes, max_points: int = 512) -> np.ndarray:
    """Fast vectorized ASCII PLY parser (~5x faster than np.loadtxt on 18k lines)."""
    txt = raw.decode("utf-8", errors="replace")
    marker = "end_header\n"
    idx = txt.find(marker)
    if idx < 0:
        marker = "end_header\r\n"
        idx = txt.find(marker)
    if idx < 0:
        return np.empty((0, 4), dtype=np.float32)
    body = txt[idx + len(marker) :]
    flat = np.fromstring(body, dtype=np.float32, sep=" ")
    if flat.size < 4:
        return np.empty((0, 4), dtype=np.float32)
    ncols = 4 if flat.size % 4 == 0 else (3 if flat.size % 3 == 0 else 4)
    n = (flat.size // ncols) * ncols
    pts = flat[:n].reshape(-1, ncols)
    if ncols == 3:
        pts = np.column_stack([pts, np.ones(len(pts), dtype=np.float32)])
    if len(pts) > max_points:
        step = max(len(pts) // max_points, 1)
        pts = pts[::step][:max_points]
    return pts.astype(np.float32)


def _select_contiguous_episodes(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    """Keep whole contiguous episodes up to max_rows without breaking sequence continuity."""
    keep_eps = []
    tot = 0
    for ep_id, grp in df.groupby("episode_id", sort=False):
        if len(grp) < T_SEQ + 2:
            continue
        keep_eps.append(ep_id)
        tot += len(grp)
        if tot >= max_rows:
            break
    return df[df["episode_id"].isin(keep_eps)].reset_index(drop=True)


def build_scenario_cache(sid: int, max_rows: int = 2400, force: bool = False) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / f"s{sid:02d}_cache.npz"
    meta_p = CACHE_DIR / f"s{sid:02d}_meta.json"
    if out_npz.exists() and meta_p.exists() and not force:
        return out_npz

    t0 = time.perf_counter()
    interim = pd.read_pickle(f"data/interim/real_data/scenario{sid}.pkl")
    df = _select_contiguous_episodes(interim, max_rows=max_rows)
    n = len(df)
    has_3d = sid in (31, 32, 33, 34)

    rd_maps = np.zeros((n, 2, 64, 64), dtype=np.float32)
    rad_pcs = np.zeros((n, 32, 4), dtype=np.float32)
    rad_feats = np.zeros((n, 36), dtype=np.float32)
    lid_pts = np.zeros((n, 512, 4), dtype=np.float32) if has_3d else np.zeros((n, 1, 4), dtype=np.float32)
    lid_bevs = np.zeros((n, 4, 48, 48), dtype=np.float32) if has_3d else np.zeros((n, 1, 1, 1), dtype=np.float32)
    lid_feats = np.zeros((n, 10), dtype=np.float32) if has_3d else np.zeros((n, 1), dtype=np.float32)

    from scipy.io import loadmat
    ground_ratios = []
    cluster_counts = []
    cfar_counts = []

    with discover_source(sid) as src:
        for i, row in df.iterrows():
            # Radar
            r_key = str(row["radar_path"])
            if r_key:
                raw_b = src.read_bytes(r_key)
                if r_key.endswith(".npy"):
                    iq = np.load(io.BytesIO(raw_b))
                else:
                    m = loadmat(io.BytesIO(raw_b))
                    iq = np.asarray(m[next(k for k in m if not k.startswith("__"))])
                rout = extract_radar_features_and_map(iq, out_map_hw=(64, 64), max_pc_points=32)
                rd_maps[i] = rout["rd_map"]
                rad_pcs[i] = rout["point_cloud"]
                rad_feats[i] = rout["features"]
                cfar_counts.append(rout["n_peaks"])

            # 3D LiDAR (.ply) for s31-34
            if has_3d and str(row["lidar_path"]):
                pts_raw = _fast_parse_ply_bytes(src.read_bytes(str(row["lidar_path"])), max_points=2048)
                pts_f = filter_points(pts_raw, minimum=(-80, -80, -3.5), maximum=(80, 80, 12.0))
                pts_f = voxel_downsample(pts_f, voxel_size=0.35)
                non_gnd, gnd, _ = segment_ground_ransac(pts_f, dist_thresh=0.28, n_iters=40)
                ground_ratios.append(float(len(gnd) / max(len(pts_f), 1)))
                bev = voxel_bev_tensor(non_gnd if len(non_gnd) > 0 else pts_f, grid_size=48)
                lid_bevs[i] = bev
                # Handcrafted object/cluster stats on non-ground
                src_pc = non_gnd if len(non_gnd) >= 20 else pts_f
                cl = cluster_points(src_pc[:512, :3], eps=1.2, min_points=4)
                cluster_counts.append(len(cl))
                if cl:
                    c0 = cl[0]
                    lf = [
                        float(len(pts_f)) / 2000.0,
                        float(len(non_gnd)) / 2000.0,
                        float(len(cl)) / 20.0,
                        float(c0["centroid"][0]) / 40.0,
                        float(c0["centroid"][1]) / 40.0,
                        float(c0["centroid"][2]) / 5.0,
                        float(c0["range_m"]) / 40.0,
                        float(c0["extent"][0]),
                        float(c0["extent"][1]),
                        float(c0["extent"][2]),
                    ]
                else:
                    lf = [float(len(pts_f)) / 2000.0, float(len(non_gnd)) / 2000.0] + [0.0] * 8
                lid_feats[i] = np.asarray(lf, dtype=np.float32)

                # Pad to 512 points prioritizing non-ground
                sub = src_pc
                if len(sub) > 512:
                    step = max(len(sub) // 512, 1)
                    sub = sub[::step][:512]
                norm_sub = np.zeros((512, 4), dtype=np.float32)
                if len(sub) > 0:
                    norm_sub[: len(sub), :3] = np.clip(sub[:, :3] / 40.0, -2.0, 2.0)
                    norm_sub[: len(sub), 3] = np.clip(sub[:, 3] / 100.0, 0.0, 1.0)
                lid_pts[i] = norm_sub

    ep_codes, _ = pd.factorize(df["episode_id"], sort=False)
    np.savez_compressed(
        out_npz,
        ep_codes=ep_codes.astype(np.int32),
        t_sec=df["t_sec"].to_numpy(np.float32),
        gps_dx=df["gps_dx_m"].to_numpy(np.float32),
        gps_dy=df["gps_dy_m"].to_numpy(np.float32),
        gps_dist=df["gps_dist_m"].to_numpy(np.float32),
        gps_ok=df["gps_ok"].to_numpy(np.float32),
        beam_index=df["beam_index"].fillna(0).to_numpy(np.int64),
        pwr_max=df["pwr_max"].to_numpy(np.float32),
        rd_maps=rd_maps,
        rad_pcs=rad_pcs,
        rad_feats=rad_feats,
        lid_pts=lid_pts,
        lid_bevs=lid_bevs,
        lid_feats=lid_feats,
    )
    meta = {
        "scenario_id": sid,
        "n_rows": n,
        "n_episodes": int(df["episode_id"].nunique()),
        "has_3d_lidar": has_3d,
        "mean_cfar_peaks": float(np.mean(cfar_counts)) if cfar_counts else 0.0,
        "mean_ground_ratio": float(np.mean(ground_ratios)) if ground_ratios else None,
        "mean_3d_clusters": float(np.mean(cluster_counts)) if cluster_counts else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(meta, meta_p)
    print(f"[cache s{sid:02d}] N={n} ep={meta['n_episodes']} cfar_peaks={meta['mean_cfar_peaks']:.1f} gnd={meta['mean_ground_ratio']} ({meta['elapsed_s']}s)", flush=True)
    return out_npz


def _make_seq_windows(sids: list[int], key: str, target_mode: str = "range_xy"):
    xs, ys, y_ok = [], [], []
    for sid in sids:
        z = np.load(CACHE_DIR / f"s{sid:02d}_cache.npz")
        ep = z["ep_codes"]
        arr = z[key]
        dx, dy, dist = z["gps_dx"], z["gps_dy"], z["gps_dist"]
        beam = np.clip((z["beam_index"] * 8) // 64, 0, 7)  # 8 coarse beam sectors
        gok = z["gps_ok"] > 0.5
        for c in np.unique(ep):
            idx = np.flatnonzero(ep == c)
            if len(idx) < T_SEQ:
                continue
            w = sliding_window_view(arr[idx], T_SEQ, axis=0)
            # numpy sliding_window_view inserts axis at end: move window axis from -1 to 1
            perm = [0, w.ndim - 1] + list(range(1, w.ndim - 1))
            w = np.transpose(w, perm)
            end = idx[T_SEQ - 1 :]
            xs.append(w.astype(np.float32))
            if target_mode == "range_xy":
                tgt = np.stack([dx[end] / 40.0, dy[end] / 40.0, dist[end] / 40.0], axis=1).astype(np.float32)
                ys.append(tgt)
                y_ok.append(gok[end])
            else:
                ys.append(beam[end].astype(np.int64))
                y_ok.append(np.ones(len(end), dtype=bool))
    X = np.concatenate(xs, axis=0)
    Y = np.concatenate(ys, axis=0)
    M = np.concatenate(y_ok, axis=0)
    return X[M], Y[M]


def train_eval_aux_model(name: str, model: nn.Module, Xtr, Ytr, Xva, Yva, Xte, Yte, task="reg", epochs=18, batch_size=64, lr=1e-3, device="cuda"):
    t0 = time.perf_counter()
    torch.manual_seed(42)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.MSELoss() if task == "reg" else nn.CrossEntropyLoss()

    best_val = 1e9 if task == "reg" else -1.0
    best_state = None
    xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(Ytr, dtype=torch.float32 if task == "reg" else torch.long)
    xv = torch.as_tensor(Xva, dtype=torch.float32)
    xte = torch.as_tensor(Xte, dtype=torch.float32)

    rng = np.random.default_rng(42)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xt))
        for i in range(0, len(xt), batch_size):
            idx = torch.as_tensor(perm[i : i + batch_size], dtype=torch.long)
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(xv), 128):
                preds.append(model(xv[i : i + 128].to(device)).cpu().numpy())
            pv = np.concatenate(preds, axis=0)
            if task == "reg":
                val_score = float(np.mean(np.abs((pv[:, 2] - Yva[:, 2]) * 40.0)))  # range MAE m
                if val_score < best_val:
                    best_val = val_score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                val_score = float((pv.argmax(axis=1) == Yva).mean())
                if val_score > best_val:
                    best_val = val_score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = [model(xte[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(xte), 128)]
        pt = np.concatenate(preds, axis=0)

    elapsed = round(time.perf_counter() - t0, 2)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if task == "reg":
        err_m = (pt - Yte) * 40.0
        mae_range = float(np.mean(np.abs(err_m[:, 2])))
        rmse_range = float(np.sqrt(np.mean(err_m[:, 2] ** 2)))
        mae_xy = float(np.mean(np.hypot(err_m[:, 0], err_m[:, 1])))
        ss_res = float(np.sum(err_m[:, 2] ** 2))
        ss_tot = float(np.sum(((Yte[:, 2] - Yte[:, 2].mean()) * 40.0) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
        res = {"params": n_params, "elapsed_s": elapsed, "val_range_mae_m": round(best_val, 3),
               "test_range_mae_m": round(mae_range, 3), "test_range_rmse_m": round(rmse_range, 3),
               "test_euclid_xy_err_m": round(mae_xy, 3), "test_range_r2": round(r2, 4)}
    else:
        acc = float((pt.argmax(axis=1) == Yte).mean())
        top2 = float(np.mean([Yte[i] in np.argsort(pt[i])[-2:] for i in range(len(Yte))]))
        res = {"params": n_params, "elapsed_s": elapsed, "val_acc": round(best_val, 4),
               "test_beam_sector_acc": round(acc, 4), "test_top2_sector_acc": round(top2, 4)}
    return res, model


def run_ssl_contrastive_probe(device="cuda") -> dict:
    """Self-supervised Radar <-> 3D LiDAR contrastive alignment (CLIP-style InfoNCE) on s31+s33 (no labels), tested on s32."""
    X_r_tr, _ = _make_seq_windows([31, 33], "rd_maps", "range_xy")
    X_l_tr, _ = _make_seq_windows([31, 33], "lid_bevs", "range_xy")
    X_r_te, Y_te = _make_seq_windows([32], "rd_maps", "range_xy")
    X_l_te, _ = _make_seq_windows([32], "lid_bevs", "range_xy")

    # Last frame cross-modal alignment
    xr_tr = torch.as_tensor(X_r_tr[:, -1], dtype=torch.float32)
    xl_tr = torch.as_tensor(X_l_tr[:, -1], dtype=torch.float32)
    xr_te = torch.as_tensor(X_r_te[:, -1], dtype=torch.float32)
    xl_te = torch.as_tensor(X_l_te[:, -1], dtype=torch.float32)

    rad_enc = Radar2DCNNEncoder(2, 64).to(device)
    lid_enc = VoxelBEVCNNEncoder(4, 64).to(device)
    opt = torch.optim.AdamW(list(rad_enc.parameters()) + list(lid_enc.parameters()), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(7)
    t0 = time.perf_counter()
    for ep in range(15):
        rad_enc.train(); lid_enc.train()
        perm = rng.permutation(len(xr_tr))
        for i in range(0, len(xr_tr), 64):
            idx = torch.as_tensor(perm[i : i + 64], dtype=torch.long)
            if len(idx) < 8:
                continue
            zr = nn.functional.normalize(rad_enc(xr_tr[idx].to(device)), dim=-1)
            zl = nn.functional.normalize(lid_enc(xl_tr[idx].to(device)), dim=-1)
            logits = (zr @ zl.T) / 0.1
            labels = torch.arange(len(idx), device=device)
            loss = 0.5 * (nn.functional.cross_entropy(logits, labels) + nn.functional.cross_entropy(logits.T, labels))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    rad_enc.eval(); lid_enc.eval()
    with torch.no_grad():
        zr_te = nn.functional.normalize(rad_enc(xr_te[:512].to(device)), dim=-1)
        zl_te = nn.functional.normalize(lid_enc(xl_te[:512].to(device)), dim=-1)
        sim = (zr_te @ zl_te.T).cpu().numpy()
        gt = np.arange(len(sim))
        top1 = float((sim.argmax(axis=1) == gt).mean())
        top5 = float(np.mean([g in np.argsort(sim[i])[-5:] for i, g in enumerate(gt)]))
        # Linear probe on frozen SSL embeddings vs range_m on unseen test s32
        zr_tr_emb = rad_enc(xr_tr.to(device)).cpu().numpy()
        zr_te_emb = rad_enc(xr_te.to(device)).cpu().numpy()

    from sklearn.linear_model import Ridge
    _, Y_tr_all = _make_seq_windows([31, 33], "rd_maps", "range_xy")
    reg = Ridge(alpha=1.0).fit(zr_tr_emb, Y_tr_all[:, 2] * 40.0)
    pred_r = reg.predict(zr_te_emb)
    mae_ssl = float(np.mean(np.abs(pred_r - Y_te[:, 2] * 40.0)))
    return {
        "n_train": int(len(xr_tr)), "n_test": int(len(xr_te)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "test_cross_modal_top1_recall_at512": round(top1, 4),
        "test_cross_modal_top5_recall_at512": round(top5, 4),
        "test_frozen_ssl_radar_linear_probe_range_mae_m": round(mae_ssl, 3),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for sid, mrows in ((31, 2000), (32, 2000), (33, 2000), (34, 2000), (9, 1200)):
        build_scenario_cache(sid, max_rows=mrows)

    train_sids, val_sids, test_sids = [31, 33], [34], [32]
    results = {"device": device, "split": {"train": train_sids, "val": val_sids, "test": test_sids}, "radar_models": {}, "lidar3d_models": {}}

    # --- 1. Radar Models (Task: Range & 2D Position Localization + Beam Sector Prediction) ---
    X_rd_tr, Y_r_tr = _make_seq_windows(train_sids, "rd_maps", "range_xy")
    X_rd_va, Y_r_va = _make_seq_windows(val_sids, "rd_maps", "range_xy")
    X_rd_te, Y_r_te = _make_seq_windows(test_sids, "rd_maps", "range_xy")

    X_rf_tr, _ = _make_seq_windows(train_sids, "rad_feats", "range_xy")
    X_rf_va, _ = _make_seq_windows(val_sids, "rad_feats", "range_xy")
    X_rf_te, _ = _make_seq_windows(test_sids, "rad_feats", "range_xy")

    X_rp_tr, _ = _make_seq_windows(train_sids, "rad_pcs", "range_xy")
    X_rp_va, _ = _make_seq_windows(val_sids, "rad_pcs", "range_xy")
    X_rp_te, _ = _make_seq_windows(test_sids, "rad_pcs", "range_xy")

    # Also beam sector classification on Radar CNN-GRU & Physical features
    _, Y_b_tr = _make_seq_windows(train_sids, "rd_maps", "beam")
    _, Y_b_va = _make_seq_windows(val_sids, "rd_maps", "beam")
    _, Y_b_te = _make_seq_windows(test_sids, "rd_maps", "beam")

    # Also cross-domain s09 physical localization check for best Radar model (note s09 has 128 chirps -> resized cleanly to 64x64!)
    X_rd_s09, Y_r_s09 = _make_seq_windows([9], "rd_maps", "range_xy")

    class FrameFeatGRU(nn.Module):
        def __init__(self, in_f, head="gru", n_out=3):
            super().__init__()
            from geosense.models.temporal import HEADS
            self.enc = RadarEncoder(in_f, hidden=64, out=64)
            self.head = HEADS[head](64, n_out)
        def forward(self, x):
            B, T, F = x.shape
            return self.head(self.enc(x.reshape(B * T, F)).reshape(B, T, -1))

    class Radar2DSingle(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = Radar2DCNNEncoder(2, 128)
            self.fc = nn.Linear(128, 3)
        def forward(self, x):
            return self.fc(self.enc(x[:, -1]))

    radar_specs = [
        ("radar_cfar_aoa_gru", FrameFeatGRU(36, "gru", 3), X_rf_tr, X_rf_va, X_rf_te),
        ("radar_2d_cnn_single", Radar2DSingle(), X_rd_tr, X_rd_va, X_rd_te),
        ("radar_cnn_gru", SensorTemporalPredictor(Radar2DCNNEncoder(2, 64), 64, 3, "gru"), X_rd_tr, X_rd_va, X_rd_te),
        ("radar_cnn_tcn", SensorTemporalPredictor(Radar2DCNNEncoder(2, 64), 64, 3, "tcn"), X_rd_tr, X_rd_va, X_rd_te),
        ("radar_transformer_tf", SensorTemporalPredictor(RadarTransformerEncoder(2, 64), 64, 3, "tf_enc"), X_rd_tr, X_rd_va, X_rd_te),
        ("radar_pointnet_gru", SensorTemporalPredictor(LiDARPointEncoder(4, 48, 64), 64, 3, "gru"), X_rp_tr, X_rp_va, X_rp_te),
    ]

    trained_rad_cnn = None
    for name, mdl, xtr, xva, xte in radar_specs:
        res, fitted = train_eval_aux_model(name, mdl, xtr, Y_r_tr, xva, Y_r_va, xte, Y_r_te, task="reg", epochs=18, device=device)
        results["radar_models"][name] = res
        if name == "radar_cnn_gru":
            trained_rad_cnn = fitted
            torch.save(fitted.state_dict(), OUT_DIR / "radar_cnn_gru_s31_33.pt")
        print(f"[Radar] {name:24s} | Test Range MAE={res['test_range_mae_m']}m | XY Err={res['test_euclid_xy_err_m']}m | R2={res['test_range_r2']}", flush=True)

    # Beam sector classification with Radar CNN-GRU
    res_beam_rad, _ = train_eval_aux_model("radar_cnn_gru_beam8", SensorTemporalPredictor(Radar2DCNNEncoder(2, 64), 64, 8, "gru"), X_rd_tr, Y_b_tr, X_rd_va, Y_b_va, X_rd_te, Y_b_te, task="cls", epochs=18, device=device)
    results["radar_models"]["radar_cnn_gru_beam8_cls"] = res_beam_rad
    print(f"[Radar Beam] acc={res_beam_rad['test_beam_sector_acc']} top2={res_beam_rad['test_top2_sector_acc']}", flush=True)

    # Cross-domain zero-shot check on s09
    if trained_rad_cnn is not None and len(X_rd_s09):
        with torch.no_grad():
            p09 = trained_rad_cnn(torch.as_tensor(X_rd_s09[:512], dtype=torch.float32, device=device)).cpu().numpy()
        mae09 = float(np.mean(np.abs((p09[:, 2] - Y_r_s09[:512, 2]) * 40.0)))
        results["radar_s09_cross_domain_zero_shot_range_mae_m"] = round(mae09, 3)

    # --- 2. 3D LiDAR Models ---
    X_lp_tr, _ = _make_seq_windows(train_sids, "lid_pts", "range_xy")
    X_lp_va, _ = _make_seq_windows(val_sids, "lid_pts", "range_xy")
    X_lp_te, _ = _make_seq_windows(test_sids, "lid_pts", "range_xy")

    X_lb_tr, _ = _make_seq_windows(train_sids, "lid_bevs", "range_xy")
    X_lb_va, _ = _make_seq_windows(val_sids, "lid_bevs", "range_xy")
    X_lb_te, _ = _make_seq_windows(test_sids, "lid_bevs", "range_xy")

    X_lf_tr, _ = _make_seq_windows(train_sids, "lid_feats", "range_xy")
    X_lf_va, _ = _make_seq_windows(val_sids, "lid_feats", "range_xy")
    X_lf_te, _ = _make_seq_windows(test_sids, "lid_feats", "range_xy")

    lidar3d_specs = [
        ("lidar3d_cluster_feats_gru", FrameFeatGRU(10, "gru", 3), X_lf_tr, X_lf_va, X_lf_te),
        ("lidar3d_pointnet_gru", SensorTemporalPredictor(LiDARPointEncoder(4, 64, 64), 64, 3, "gru"), X_lp_tr, X_lp_va, X_lp_te),
        ("lidar3d_pointnetpp_gru", SensorTemporalPredictor(PointNetPlusPlusEncoder(4, 64, n_centers=32, k_neighbors=12), 64, 3, "gru"), X_lp_tr, X_lp_va, X_lp_te),
        ("lidar3d_dgcnn_gru", SensorTemporalPredictor(DGCNNEncoder(4, 64, k=8, subsample=64), 64, 3, "gru"), X_lp_tr, X_lp_va, X_lp_te),
        ("lidar3d_voxel_bev_cnn_gru", SensorTemporalPredictor(VoxelBEVCNNEncoder(4, 64), 64, 3, "gru"), X_lb_tr, X_lb_va, X_lb_te),
        ("lidar3d_point_transformer_gru", SensorTemporalPredictor(PointTransformerEncoder(4, 64, n_pts=48, heads=4), 64, 3, "gru"), X_lp_tr, X_lp_va, X_lp_te),
    ]

    for name, mdl, xtr, xva, xte in lidar3d_specs:
        res, fitted = train_eval_aux_model(name, mdl, xtr, Y_r_tr, xva, Y_r_va, xte, Y_r_te, task="reg", epochs=18, batch_size=32, device=device)
        results["lidar3d_models"][name] = res
        if name == "lidar3d_voxel_bev_cnn_gru":
            torch.save(fitted.state_dict(), OUT_DIR / "lidar3d_voxel_bev_gru_s31_33.pt")
        print(f"[3D LiDAR] {name:28s} | Test Range MAE={res['test_range_mae_m']}m | XY Err={res['test_euclid_xy_err_m']}m | R2={res['test_range_r2']}", flush=True)

    res_beam_lid, _ = train_eval_aux_model("lidar3d_voxel_bev_beam8_cls", SensorTemporalPredictor(VoxelBEVCNNEncoder(4, 64), 64, 8, "gru"), X_lb_tr, Y_b_tr, X_lb_va, Y_b_va, X_lb_te, Y_b_te, task="cls", epochs=18, device=device)
    results["lidar3d_models"]["lidar3d_voxel_bev_beam8_cls"] = res_beam_lid
    print(f"[3D LiDAR Beam] acc={res_beam_lid['test_beam_sector_acc']} top2={res_beam_lid['test_top2_sector_acc']}", flush=True)

    # --- 3. Self-Supervised Radar <-> 3D LiDAR Cross-Modal Alignment ---
    results["ssl_radar_lidar3d"] = run_ssl_contrastive_probe(device=device)
    print("[SSL Radar<->3DLiDAR]", results["ssl_radar_lidar3d"], flush=True)

    # Summary plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    r_names = [k for k in results["radar_models"] if "beam" not in k]
    r_maes = [results["radar_models"][k]["test_range_mae_m"] for k in r_names]
    ax1.barh(r_names, r_maes, color="#2563eb", alpha=0.85)
    ax1.set_xlabel("Unseen Test Range MAE (m)")
    ax1.set_title("Radar Models: Vehicle Range Estimation (Test=s32)")
    ax1.grid(axis="x", alpha=0.3)

    l_names = [k for k in results["lidar3d_models"] if "beam" not in k]
    l_maes = [results["lidar3d_models"][k]["test_range_mae_m"] for k in l_names]
    ax2.barh(l_names, l_maes, color="#059669", alpha=0.85)
    ax2.set_xlabel("Unseen Test Range MAE (m)")
    ax2.set_title("3D LiDAR Models: Vehicle Range Estimation (Test=s32)")
    ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "radar_lidar3d_auxiliary_benchmark.png", dpi=150)
    plt.close(fig)

    atomic_write_json(results, OUT_DIR / "radar_lidar3d_results.json")
    print(f"Saved {OUT_DIR / 'radar_lidar3d_results.json'}")


if __name__ == "__main__":
    main()
