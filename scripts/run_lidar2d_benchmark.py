"""Phase 4.1: Complete Real 2D LiDAR Blockage Prediction Pipeline (Scenarios 24-29).

Extracts polar 64-bin range/SCR profiles, 32x32 2-channel BEV occupancy grids, and 2D point sets
directly from real .mat files in blockage scenarios (train=[25,26,29], val=[28], test=[24,27]),
and compares Handcrafted GRU, Polar 1D-CNN+GRU, BEV 2D-CNN+GRU, PointNet-2D+GRU, and Polar 1D-CNN+TCN
across multi-horizon blockage prediction (0.5 s, 1.0 s, 2.0 s).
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
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import SCENARIO_ARCHIVE_MAP, ScenarioSource, discover_source
from geosense.data.real_features import LIDAR_FEATS, REAL_HORIZON_COLS
from geosense.models.sensor_encoders import (
    BEVRangeCNN2DLidar,
    PointNet2DLidar,
    PolarCNN2DLidar,
    SensorTemporalPredictor,
)
from geosense.models.temporal import GRUHead
from geosense.models.trainer import TrainConfig, ece, _masked_bce
from geosense.sensors.lidar2d import lidar2d_bev_grid, polar_profile_64, sample_lidar2d_points
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


CACHE_DIR = Path("data/features/real_data/lidar2d_cache")
OUT_DIR = Path("results/real_data/lidar2d")
FIG_DIR = Path("results/figures")
T_SEQ = 10


def _pick_episodes(episodes: list[pd.DataFrame], max_rows: int = 35000) -> list[pd.DataFrame]:
    """Select whole contiguous episodes (prioritizing episodes that contain positive blockage events)."""
    pos_eps = [ep for ep in episodes if (ep["blocked"] == 1).any()]
    neg_eps = [ep for ep in episodes if not (ep["blocked"] == 1).any()]
    picked = []
    tot = 0
    for ep in pos_eps + neg_eps:
        if len(ep) > max_rows and not picked:
            # Truncate cleanly at a trailing index (still 100% contiguous real recording)
            picked.append(ep.iloc[:max_rows].copy())
            break
        if tot + len(ep) <= max_rows:
            picked.append(ep)
            tot += len(ep)
    return picked


def cache_scenario_lidar2d(sid: int, max_rows: int = 15000, force: bool = False) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = CACHE_DIR / f"s{sid:02d}_lidar2d.npz"
    if out_npz.exists() and not force:
        return out_npz

    t0 = time.perf_counter()
    episodes = pd.read_pickle(f"data/processed/real_data/scenario{sid}_episodes.pkl")
    picked = _pick_episodes(episodes, max_rows=max_rows)
    df_sub = pd.concat(picked, ignore_index=True)
    n = len(df_sub)
    polar_arr = np.zeros((n, 2, 32), dtype=np.float16)
    bev_arr = np.zeros((n, 2, 32, 32), dtype=np.float16)
    pts_arr = np.zeros((n, 64, 4), dtype=np.float16)

    # Read from raw ZIP sequentially when present (orders of magnitude faster than 30k NTFS opens on Windows)
    zp = Path("data/raw") / SCENARIO_ARCHIVE_MAP[sid]
    src_ctx = ScenarioSource(sid, extracted_root=None, zip_path=zp) if zp.exists() else discover_source(sid)
    with src_ctx as src:
        raw_csv = src.read_csv()
        idx_col = "index" if "index" in raw_csv.columns else "Index"
        raw_csv = raw_csv.drop_duplicates(subset=[idx_col]).set_index(idx_col)
        aligned = raw_csv.reindex(df_sub["sample_index"].to_numpy())
        u_lid = aligned["unit1_lidar"].tolist()
        u_scr = aligned["unit1_lidar_SCR"].tolist()
        for i, (lv, sv) in enumerate(zip(u_lid, u_scr)):
            raw_p, scr_p = None, None
            rk, _ = src.resolve_member(lv, repair_npy_to_mat=True)
            sk, _ = src.resolve_member(sv, repair_npy_to_mat=True)
            if rk:
                try:
                    raw_p = np.asarray(loadmat(io.BytesIO(src.read_bytes(rk)))["data"], dtype=np.float32)
                except Exception:
                    raw_p = None
            if sk:
                try:
                    scr_p = np.asarray(loadmat(io.BytesIO(src.read_bytes(sk)))["data"], dtype=np.float32)
                except Exception:
                    scr_p = None
            polar_arr[i] = polar_profile_64(raw_p, scr_p).astype(np.float16)
            bev_arr[i] = lidar2d_bev_grid(raw_p, scr_p, grid_size=32).astype(np.float16)
            pts_arr[i] = sample_lidar2d_points(raw_p, scr_p, max_points=64).astype(np.float16)

    ep_codes, _ = pd.factorize(df_sub["episode_id"], sort=False)
    np.savez_compressed(
        out_npz,
        ep_codes=ep_codes.astype(np.int32),
        blocked=df_sub["blocked"].to_numpy(np.int16),
        y=df_sub[list(REAL_HORIZON_COLS)].to_numpy(np.float32),
        feats=df_sub[LIDAR_FEATS].to_numpy(np.float32),
        polar=polar_arr,
        bev=bev_arr,
        pts=pts_arr,
    )
    print(f"[2D LiDAR cache s{sid:02d}] N={n} pos_y1={int(np.nansum(df_sub['y_1']==1))} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out_npz


def _build_windows(sids: list[int], key: str):
    xs, ys = [], []
    for sid in sids:
        z = np.load(CACHE_DIR / f"s{sid:02d}_lidar2d.npz")
        ep = z["ep_codes"]
        arr = z[key]
        blk = z["blocked"]
        y = z["y"]
        for c in np.unique(ep):
            idx = np.flatnonzero(ep == c)
            if len(idx) < T_SEQ:
                continue
            w = sliding_window_view(arr[idx], T_SEQ, axis=0)
            perm = [0, w.ndim - 1] + list(range(1, w.ndim - 1))
            w = np.transpose(w, perm)
            end = idx[T_SEQ - 1 :]
            keep = (blk[end] == 0) & ~np.isnan(y[end]).all(axis=1)
            if keep.any():
                xs.append(w[keep].astype(np.float32))
                ys.append(y[end][keep].astype(np.float32))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def train_eval_2d(name: str, model: torch.nn.Module, Xtr, Ytr, Xva, Yva, Xte, Yte, epochs=18, batch_size=128, device="cuda"):
    t0 = time.perf_counter()
    torch.manual_seed(42)
    model = model.to(device)
    pw = []
    for h in range(3):
        m = ~np.isnan(Ytr[:, h])
        pos = max(float(Ytr[m, h].sum()), 1.0)
        pw.append(float(np.clip((m.sum() - pos) / pos, 1.0, 20.0)))
    pos_w = torch.tensor(pw, device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(Ytr, dtype=torch.float32)
    xv = torch.as_tensor(Xva, dtype=torch.float32)
    xte = torch.as_tensor(Xte, dtype=torch.float32)
    best_ap, best_st = -1.0, None
    rng = np.random.default_rng(42)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xt))
        for i in range(0, len(xt), batch_size):
            idx = torch.as_tensor(perm[i : i + batch_size], dtype=torch.long)
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = _masked_bce(model(xb), yb, pos_w)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        with torch.no_grad():
            pv = np.concatenate([torch.sigmoid(model(xv[i : i + 256].to(device)).float()).cpu().numpy() for i in range(0, len(xv), 256)])
            aps = [average_precision_score(Yva[~np.isnan(Yva[:, h]), h], pv[~np.isnan(Yva[:, h]), h]) for h in range(3)]
            val_ap = float(np.mean(aps))
            if val_ap > best_ap:
                best_ap = val_ap
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_st:
        model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        pv = np.concatenate([torch.sigmoid(model(xv[i : i + 256].to(device)).float()).cpu().numpy() for i in range(0, len(xv), 256)])
        pte = np.concatenate([torch.sigmoid(model(xte[i : i + 256].to(device)).float()).cpu().numpy() for i in range(0, len(xte), 256)])

    out = {"params": sum(p.numel() for p in model.parameters() if p.requires_grad), "elapsed_s": round(time.perf_counter() - t0, 2), "val_mean_ap": round(best_ap, 4)}
    for h, hc in enumerate(REAL_HORIZON_COLS):
        mv = ~np.isnan(Yva[:, h]); yyv, ppv = Yva[mv, h].astype(int), pv[mv, h]
        best_f1, thr = -1.0, 0.5
        for t in np.linspace(0.1, 0.9, 17):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1, thr = f1, float(t)
        m = ~np.isnan(Yte[:, h]); yy, pp = Yte[m, h].astype(int), pte[m, h]
        _, _, f1t, _ = precision_recall_fscore_support(yy, (pp >= thr).astype(int), average="binary", zero_division=0)
        out[hc] = {
            "pr_auc": round(float(average_precision_score(yy, pp)), 4),
            "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
            "f1": round(float(f1t), 4),
            "ece": round(ece(yy, pp), 4),
            "thr": thr,
        }
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for sid in (24, 25, 26, 27, 28, 29):
        cache_scenario_lidar2d(sid, max_rows=15000)

    train_s, val_s, test_s = [25, 26, 29], [28], [24, 27]
    results = {"device": device, "splits": {"train": train_s, "val": val_s, "test": test_s}, "models": {}}

    class HandcraftedGRU(torch.nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.proj = torch.nn.Linear(d_in, 64)
            self.head = GRUHead(64, 3)
        def forward(self, x):
            return self.head(torch.gelu(self.proj(x)) if hasattr(torch, "gelu") else torch.nn.functional.gelu(self.proj(x)))

    Xf_tr, Y_tr = _build_windows(train_s, "feats")
    Xf_va, Y_va = _build_windows(val_s, "feats")
    Xf_te, Y_te = _build_windows(test_s, "feats")
    # Train-only normalization for handcrafted feats
    mu = Xf_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.where(Xf_tr.std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, Xf_tr.std(axis=(0, 1), keepdims=True))
    Xf_tr = (Xf_tr - mu) / sd; Xf_va = (Xf_va - mu) / sd; Xf_te = (Xf_te - mu) / sd

    Xp_tr, _ = _build_windows(train_s, "polar"); Xp_va, _ = _build_windows(val_s, "polar"); Xp_te, _ = _build_windows(test_s, "polar")
    Xb_tr, _ = _build_windows(train_s, "bev"); Xb_va, _ = _build_windows(val_s, "bev"); Xb_te, _ = _build_windows(test_s, "bev")
    Xpt_tr, _ = _build_windows(train_s, "pts"); Xpt_va, _ = _build_windows(val_s, "pts"); Xpt_te, _ = _build_windows(test_s, "pts")

    specs = [
        ("lidar2d_handcrafted_gru", HandcraftedGRU(Xf_tr.shape[-1]), Xf_tr, Xf_va, Xf_te),
        ("lidar2d_polar_cnn_gru", SensorTemporalPredictor(PolarCNN2DLidar(2, 64), 64, 3, "gru"), Xp_tr, Xp_va, Xp_te),
        ("lidar2d_bev_cnn_gru", SensorTemporalPredictor(BEVRangeCNN2DLidar(2, 64), 64, 3, "gru"), Xb_tr, Xb_va, Xb_te),
        ("lidar2d_pointnet_gru", SensorTemporalPredictor(PointNet2DLidar(4, 64), 64, 3, "gru"), Xpt_tr, Xpt_va, Xpt_te),
        ("lidar2d_polar_cnn_tcn", SensorTemporalPredictor(PolarCNN2DLidar(2, 64), 64, 3, "tcn"), Xp_tr, Xp_va, Xp_te),
    ]

    for name, mdl, xtr, xva, xte in specs:
        res = train_eval_2d(name, mdl, xtr, Y_tr, xva, Y_va, xte, Y_te, epochs=18, device=device)
        results["models"][name] = res
        print(f"[2D LiDAR] {name:26s} | 0.5s AP={res['y_0.5']['pr_auc']:.4f} | 1.0s AP={res['y_1']['pr_auc']:.4f} AUC={res['y_1']['roc_auc']:.4f} | 2.0s AP={res['y_2']['pr_auc']:.4f}", flush=True)

    # Plot
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    mnames = list(results["models"].keys())
    x = np.arange(len(mnames)); w = 0.25
    ax.bar(x - w, [results["models"][k]["y_0.5"]["pr_auc"] for k in mnames], w, label="0.5 s")
    ax.bar(x, [results["models"][k]["y_1"]["pr_auc"] for k in mnames], w, label="1.0 s")
    ax.bar(x + w, [results["models"][k]["y_2"]["pr_auc"] for k in mnames], w, label="2.0 s")
    ax.set_xticks(x); ax.set_xticklabels(mnames, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Unseen Test PR-AUC (s24 + s27)"); ax.set_title("2D LiDAR Blockage Architecture Comparison")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "lidar2d_architecture_comparison.png", dpi=150); plt.close(fig)

    atomic_write_json(results, OUT_DIR / "lidar2d_benchmark.json")
    print(f"Saved {OUT_DIR / 'lidar2d_benchmark.json'}")


if __name__ == "__main__":
    main()
