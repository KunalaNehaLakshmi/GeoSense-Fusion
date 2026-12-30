"""Phase 25 Stage D (Part 8): 2D LiDAR Representation, Corridor Motion & Multi-Seed Verification.

Preserves Phase 22 lidar2d_bev_cnn_gru (0.7397 +/- 0.0229) untouched.
Compares strictly on Val [28] (and reports s24 vs s27 Test + FA/min):
1. p22_bev_cnn_gru_ref       (Phase 22 BEV CNN-GRU reference)
2. p25_corridor_bev_gru      (4-ch BEV [raw, scr, |delta_scr|, corridor_prior] + GRU)
3. p25_corridor_res_bev_gru  (4-ch BEV + GroupNorm residual stem + dropout=0.2 + GRU)
4. p25_corridor_res_bev_tcn  (4-ch BEV + GroupNorm + ResDilatedTCN)
5. p25_bev_plus_lidar_feats  (BEVRangeCNN + explicit LIDAR_FEATS cluster/angle kinematics + GRU)
6. p25_pointnet_gru_ref      (PointNet2DLidar + GRU point-based baseline)

Runs 3-seed confirmation (0, 1, 2) on Validation-selected best candidate vs BEV CNN-GRU baseline.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.real_features import LIDAR_FEATS, REAL_HORIZON_COLS
from geosense.decision.handoff import HandoffConfig, simulate_handoff
from geosense.models.phase24_models import masked_bce_with_options
from geosense.models.phase25_models import BEVCorridorCNNPredictor
from geosense.models.sensor_encoders import BEVRangeCNN2DLidar, PointNet2DLidar, SensorTemporalPredictor
from geosense.models.temporal import GRUHead
from geosense.models.trainer import ece

ROOT = Path(__file__).resolve().parents[1]
CACHE_L2D = ROOT / "data/features/real_data/lidar2d_cache"
PROC_DIR = ROOT / "data/processed/real_data"
OUT_DIR = ROOT / "results/real_data/phase25/stage_d_lidar2d"
T_SEQ = 10


class BEVWithTabLidarNet(torch.nn.Module):
    def __init__(self, tab_dim: int = 11, out: int = 64, dropout: float = 0.2):
        super().__init__()
        self.bev = BEVRangeCNN2DLidar(2, out)
        self.tab = torch.nn.Sequential(torch.nn.Linear(tab_dim, out // 2), torch.nn.LayerNorm(out // 2), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.fuse = torch.nn.Sequential(torch.nn.Linear(out + out // 2, out), torch.nn.LayerNorm(out), torch.nn.GELU())
        self.head = GRUHead(out, 3, dropout=dropout)

    def forward(self, x_bev: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        B, T = x_bev.shape[:2]
        zb = self.bev(x_bev.reshape(B * T, *x_bev.shape[2:])).reshape(B, T, -1)
        zt = self.tab(x_tab)
        return self.head(self.fuse(torch.cat([zb, zt], dim=-1)))


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _pick_episodes(episodes: list[pd.DataFrame], max_rows: int = 15000) -> list[pd.DataFrame]:
    pos_eps = [ep for ep in episodes if (ep["blocked"] == 1).any()]
    neg_eps = [ep for ep in episodes if not (ep["blocked"] == 1).any()]
    picked, tot = [], 0
    for ep in pos_eps + neg_eps:
        if len(ep) > max_rows and not picked:
            picked.append(ep.iloc[:max_rows].copy())
            break
        if tot + len(ep) <= max_rows:
            picked.append(ep)
            tot += len(ep)
    return picked


def _load_split_all(sids: list[int], tab_stats: dict | None = None):
    bevs, pts_l, tabs_l, ys_l, sids_l, ep_info = [], [], [], [], [], {}
    raw_tabs_for_stats = []
    scen_bundles = []
    for sid in sids:
        z = np.load(CACHE_L2D / f"s{sid:02d}_lidar2d.npz")
        episodes = pd.read_pickle(PROC_DIR / f"scenario{sid}_episodes.pkl")
        df_sub = pd.concat(_pick_episodes(episodes, max_rows=15000), ignore_index=True)
        assert len(df_sub) == len(z["blocked"])
        raw_t = np.nan_to_num(df_sub[list(LIDAR_FEATS)].to_numpy(np.float32, copy=True), 0.0)
        raw_tabs_for_stats.append(raw_t)
        ep_info[sid] = (df_sub, z, raw_t)
        scen_bundles.append((sid, z, raw_t))

    if tab_stats is None:
        cat_t = np.concatenate(raw_tabs_for_stats, axis=0)
        tab_stats = {
            "mean": cat_t.mean(axis=0),
            "std": np.where(cat_t.std(axis=0) > 1e-6, cat_t.std(axis=0), 1.0),
        }

    for sid, z, raw_t in scen_bundles:
        norm_t = np.clip((raw_t - tab_stats["mean"]) / tab_stats["std"], -8.0, 8.0).astype(np.float32)
        ep_info[sid] = (ep_info[sid][0], z, norm_t)
        ep, bev, pts, blk, y = z["ep_codes"], z["bev"], z["pts"], z["blocked"], z["y"]
        for c in np.unique(ep):
            idx = np.flatnonzero(ep == c)
            if len(idx) < T_SEQ:
                continue
            wb = np.transpose(sliding_window_view(bev[idx], T_SEQ, axis=0), (0, 4, 1, 2, 3))
            wp = np.transpose(sliding_window_view(pts[idx], T_SEQ, axis=0), (0, 3, 1, 2))
            wt = np.transpose(sliding_window_view(norm_t[idx], T_SEQ, axis=0), (0, 2, 1))
            end = idx[T_SEQ - 1 :]
            keep = (blk[end] == 0) & ~np.isnan(y[end]).all(axis=1)
            if keep.any():
                bevs.append(wb[keep].astype(np.float32))
                pts_l.append(wp[keep].astype(np.float32))
                tabs_l.append(wt[keep].astype(np.float32))
                ys_l.append(y[end][keep].astype(np.float32))
                sids_l.append(np.full(int(keep.sum()), sid, dtype=np.int32))
    return {
        "bev": np.concatenate(bevs, axis=0),
        "pts": np.concatenate(pts_l, axis=0),
        "tab": np.concatenate(tabs_l, axis=0),
        "y": np.concatenate(ys_l, axis=0),
        "sid": np.concatenate(sids_l, axis=0),
    }, ep_info, tab_stats


def _eval_3h(y_true: np.ndarray, probs: np.ndarray, thrs: list[float]) -> dict:
    out = {}
    for h, hc in enumerate(REAL_HORIZON_COLS):
        m = ~np.isnan(y_true[:, h]); yy = y_true[m, h].astype(int)
        pp = np.clip(probs[m, h].astype(float), 1e-7, 1.0 - 1e-7)
        pred = (pp >= thrs[h]).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(yy, pred, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
        out[hc] = {
            "n": int(m.sum()), "pos": int(yy.sum()), "threshold": float(thrs[h]),
            "pr_auc": round(float(average_precision_score(yy, pp)), 4),
            "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
            "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
            "ece": round(float(ece(yy, pp)), 4), "brier": round(float(brier_score_loss(yy, pp)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
    out["mean_pr_auc"] = round(float(np.mean([out[hc]["pr_auc"] for hc in REAL_HORIZON_COLS])), 4)
    return out


def _eval_handoff(model, cal: dict, ep_info: dict, mode: str, va_ep_info: dict, device: str) -> dict:
    def _score_ep_dict(info_d):
        out_r = {}
        for sid, (df_sub, z, norm_t) in info_d.items():
            for c in np.unique(z["ep_codes"]):
                idx = np.flatnonzero(z["ep_codes"] == c)
                df_ep = df_sub.iloc[idx]
                if len(idx) <= 30 or not df_ep["t_sec"].notna().all():
                    continue
                if mode == "pts":
                    w = np.transpose(sliding_window_view(z["pts"][idx], T_SEQ, axis=0), (0, 3, 1, 2)).astype(np.float32)
                    args_l = [(w[i : i + 256],) for i in range(0, len(w), 256)]
                elif mode == "bev_tab":
                    wb = np.transpose(sliding_window_view(z["bev"][idx], T_SEQ, axis=0), (0, 4, 1, 2, 3)).astype(np.float32)
                    wt = np.transpose(sliding_window_view(norm_t[idx], T_SEQ, axis=0), (0, 2, 1)).astype(np.float32)
                    args_l = [(wb[i : i + 256], wt[i : i + 256]) for i in range(0, len(wb), 256)]
                else:
                    w = np.transpose(sliding_window_view(z["bev"][idx], T_SEQ, axis=0), (0, 4, 1, 2, 3)).astype(np.float32)
                    args_l = [(w[i : i + 256],) for i in range(0, len(w), 256)]
                with torch.no_grad():
                    zs = np.concatenate([model(*[torch.as_tensor(a, device=device) for a in antup]).float().cpu().numpy() for antup in args_l])
                pr = 1.0 / (1.0 + np.exp(-np.clip(zs * np.asarray(cal["a"]) + np.asarray(cal["b"]), -40.0, 40.0)))
                risk = np.zeros(len(idx)); risk[T_SEQ - 1 :] = pr.max(axis=1); risk[z["blocked"][idx] == 1] = 0.0
                out_r[(sid, int(c))] = (df_ep["t_sec"].to_numpy(), risk, (z["blocked"][idx] == 1).astype(bool))
        return out_r

    rv = _score_ep_dict(va_ep_info)
    rt = _score_ep_dict(ep_info)
    best_red, thr_ho = -1e9, 0.5
    for t in np.arange(0.15, 0.90, 0.05):
        red = sum(simulate_handoff(ts, rk, blk, HandoffConfig(risk_threshold=float(t)))["outage_reduction_s"] for ts, rk, blk in rv.values())
        if red > best_red: best_red, thr_ho = red, float(t)

    sims = [simulate_handoff(ts, rk, blk, HandoffConfig(risk_threshold=thr_ho)) for ts, rk, blk in rt.values()]
    dur = sum(float(ts[-1] - ts[0]) for ts, _, _ in rt.values()) / 60.0
    n_ev = sum(s["n_events"] for s in sims); det = sum(s["n_success"] + s["n_late"] for s in sims); fa = sum(s["false_alarms"] for s in sims)
    reac = sum(s["reactive_outage_s"] for s in sims); proac = sum(s["proactive_outage_s"] for s in sims)
    return {
        "val_handoff_thr": round(thr_ho, 2), "n_events": n_ev,
        "event_detection_rate": round(det / max(n_ev, 1), 4),
        "fa_per_min": round(fa / max(dur, 1e-9), 2),
        "outage_reduction_pct": round(100.0 * (reac - proac) / max(reac, 1e-9), 2),
    }


def _train_eval_l2d(name: str, mode: str, ctor_fn, tr_d, va_d, te_d, va_ep, te_ep, lr: float = 1.5e-3, wd: float = 1e-4, epochs: int = 18, seed: int = 0, device: str = "cuda") -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    mdl = ctor_fn().to(device)
    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"

    def _batch(d, idx):
        if mode == "pts":
            return (torch.as_tensor(d["pts"][idx], dtype=torch.float32, device=device),)
        if mode == "bev_tab":
            return (torch.as_tensor(d["bev"][idx], dtype=torch.float32, device=device),
                    torch.as_tensor(d["tab"][idx], dtype=torch.float32, device=device))
        return (torch.as_tensor(d["bev"][idx], dtype=torch.float32, device=device),)

    def _pred(d):
        mdl.eval(); zs = []
        with torch.no_grad():
            for i in range(0, len(d["y"]), 512):
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(*_batch(d, slice(i, i + 512))).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        best_st, cal, thrs = ck["best_model"], ck["calibration"], ck["val_thrs"]
        mdl.load_state_dict(best_st)
        zv = _pred(va_d)
        pv_cal = 1.0 / (1.0 + np.exp(-np.clip(zv * np.asarray(cal["a"]) + np.asarray(cal["b"]), -40.0, 40.0)))
    else:
        y_tr = tr_d["y"]
        pw = [float(np.clip(((~np.isnan(y_tr[:, h])).sum() - max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0)) / max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
        pos_w = torch.tensor(pw, dtype=torch.float32, device=device)

        opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

        # Stage BEV/Tab tensors on GPU (< 400 MB) to avoid PCIe transfer overhead per mini-batch
        tr_gpu = {}
        if device == "cuda":
            if mode == "pts":
                tr_gpu["pts"] = torch.as_tensor(tr_d["pts"], dtype=torch.float32, device=device)
            else:
                tr_gpu["bev"] = torch.as_tensor(tr_d["bev"], dtype=torch.float32, device=device)
                if mode == "bev_tab":
                    tr_gpu["tab"] = torch.as_tensor(tr_d["tab"], dtype=torch.float32, device=device)
            tr_gpu["y"] = torch.as_tensor(y_tr, dtype=torch.float32, device=device)

        best_ap, best_st = -1.0, None
        rng = np.random.default_rng(seed)
        bs = 256
        for _ in range(epochs):
            mdl.train()
            perm = rng.permutation(len(y_tr))
            for i in range(0, len(y_tr), bs):
                idx = perm[i : i + bs]
                if tr_gpu:
                    it = torch.as_tensor(idx, dtype=torch.long, device=device)
                    inps = (tr_gpu["pts"][it],) if mode == "pts" else ((tr_gpu["bev"][it], tr_gpu["tab"][it]) if mode == "bev_tab" else (tr_gpu["bev"][it],))
                    yb = tr_gpu["y"][it]
                else:
                    inps = _batch(tr_d, idx)
                    yb = torch.as_tensor(y_tr[idx], dtype=torch.float32, device=device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    loss = masked_bce_with_options(mdl(*inps), yb, pos_w)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            sched.step()
            zv = _pred(va_d)
            pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
            vap = float(np.mean([average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, h]), h], pv[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]))
            if vap > best_ap:
                best_ap = vap; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}

        if best_st:
            mdl.load_state_dict(best_st)
        zv = _pred(va_d)
        a, b = [], []
        for h in range(3):
            mv = ~np.isnan(va_d["y"][:, h])
            lr_c = LogisticRegression(C=1e4).fit(zv[mv, h : h + 1], va_d["y"][mv, h].astype(int))
            a.append(float(lr_c.coef_[0, 0])); b.append(float(lr_c.intercept_[0]))
        cal = {"a": a, "b": b}
        pv_cal = 1.0 / (1.0 + np.exp(-np.clip(zv * np.asarray(a) + np.asarray(b), -40.0, 40.0)))
        thrs = []
        for h in range(3):
            mv = ~np.isnan(va_d["y"][:, h]); yyv, ppv = va_d["y"][mv, h].astype(int), pv_cal[mv, h]
            bf, bt = -1.0, 0.5
            for t in np.linspace(0.10, 0.85, 16):
                _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
                if f1 > bf: bf, bt = float(f1), float(t)
            thrs.append(bt)

        buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs}, buf)
        atomic_write_bytes(buf.getvalue(), ckpt_p)

    def _pl(z): return 1.0 / (1.0 + np.exp(-np.clip(z * np.asarray(cal["a"]) + np.asarray(cal["b"]), -40.0, 40.0)))
    val_m = _eval_3h(va_d["y"], pv_cal, thrs)
    pte = _pl(_pred(te_d))
    te_m = _eval_3h(te_d["y"], pte, thrs)
    s24 = _eval_3h(te_d["y"][te_d["sid"] == 24], pte[te_d["sid"] == 24], thrs)
    s27 = _eval_3h(te_d["y"][te_d["sid"] == 27], pte[te_d["sid"] == 27], thrs)
    ho = _eval_handoff(mdl, cal, te_ep, mode, va_ep, device)

    m_re = ctor_fn().to(device)
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    m_re.load_state_dict(ck["best_model"]); m_re.eval()
    zs_re = []
    with torch.no_grad():
        for i in range(0, len(te_d["y"]), 512):
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                zs_re.append(m_re(*_batch(te_d, slice(i, i + 512))).float().cpu().numpy())
    re_diff = float(np.max(np.abs(_pl(np.concatenate(zs_re)) - pte)))

    pred_p = OUT_DIR / f"{name}_s{seed}_test_preds.npz"
    buf_p = io.BytesIO(); np.savez_compressed(buf_p, y_true=te_d["y"], probs=pte, sid=te_d["sid"])
    atomic_write_bytes(buf_p.getvalue(), pred_p)

    sha = _sha256(ckpt_p)
    mdl = m_re = None
    gc.collect()
    if device == "cuda": torch.cuda.empty_cache()
    return {
        "name": name, "seed": seed, "val_y1_pr_auc": val_m["y_1"]["pr_auc"], "val_mean_pr_auc": val_m["mean_pr_auc"],
        "val_metrics": val_m, "combined_test": te_m, "s24_test": s24, "s27_test": s27,
        "handoff": ho, "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha,
        "reload_diff": re_diff, "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr_d, _, tstats = _load_split_all([25, 26, 29])
    va_d, va_ep, _ = _load_split_all([28], tstats)
    te_d, te_ep, _ = _load_split_all([24, 27], tstats)

    candidates = [
        ("p22_bev_cnn_gru_ref", "bev", lambda: SensorTemporalPredictor(BEVRangeCNN2DLidar(2, 64), 64, 3, "gru"), 1.5e-3, 1e-4),
        ("p25_corridor_bev_gru", "bev", lambda: BEVCorridorCNNPredictor(out=64, head_kind="gru", res_blocks=False, dropout=0.15), 1.5e-3, 2e-4),
        ("p25_corridor_res_bev_gru", "bev", lambda: BEVCorridorCNNPredictor(out=64, head_kind="gru", res_blocks=True, dropout=0.20), 1.2e-3, 3e-4),
        ("p25_corridor_res_bev_tcn", "bev", lambda: BEVCorridorCNNPredictor(out=64, head_kind="res_tcn", res_blocks=True, dropout=0.20), 1.2e-3, 3e-4),
        ("p25_bev_plus_lidar_feats", "bev_tab", lambda: BEVWithTabLidarNet(11, out=64, dropout=0.20), 1.2e-3, 3e-4),
        ("p25_pointnet_gru_ref", "pts", lambda: SensorTemporalPredictor(PointNet2DLidar(4, 64), 64, 3, "gru"), 1.5e-3, 1e-4),
    ]

    print("=== STAGE D: 2D LIDAR SEED-0 SCREENING ===", flush=True)
    seed0 = []
    for name, mode, ctor, lr, wd in candidates:
        r = _train_eval_l2d(name, mode, ctor, tr_d, va_d, te_d, va_ep, te_ep, lr=lr, wd=wd, epochs=18, seed=0, device=device)
        seed0.append(r)
        m1 = r["combined_test"]["y_1"]
        print(f"  [{name:25s}] Val(mean={r['val_mean_pr_auc']:.4f}, y1={r['val_y1_pr_auc']:.4f}) | "
              f"Test(y05={r['combined_test']['y_0.5']['pr_auc']:.4f}, y1={m1['pr_auc']:.4f}, s24={r['s24_test']['y_1']['pr_auc']:.4f}, s27={r['s27_test']['y_1']['pr_auc']:.4f}, "
              f"ECE={m1['ece']:.4f}, FA/m={r['handoff']['fa_per_min']}) [{r['elapsed_s']}s]", flush=True)

    # Free unused pts/tab before multi-seed BEV runs to keep host RAM low
    import gc
    for dd in (tr_d, va_d, te_d):
        dd.pop("pts", None); dd.pop("tab", None)
    gc.collect()

    # Confirm baseline + top non-baseline Val candidate across 3 seeds (0, 1, 2)
    cmap = {c[0]: c for c in candidates}
    non_ref = max([r for r in seed0 if r["name"] != "p22_bev_cnn_gru_ref"], key=lambda r: (r["val_mean_pr_auc"], r["val_y1_pr_auc"]))
    multiseed = {}
    for cname in ("p22_bev_cnn_gru_ref", non_ref["name"]):
        _, mode, ctor, lr, wd = cmap[cname]
        runs = [next(r for r in seed0 if r["name"] == cname)]
        for sd in (1, 2):
            rs = _train_eval_l2d(cname, mode, ctor, tr_d, va_d, te_d, va_ep, te_ep, lr=lr, wd=wd, epochs=18, seed=sd, device=device)
            runs.append(rs)
            print(f"  [3-Seed {cname} s{sd}] Val_y1={rs['val_y1_pr_auc']:.4f} | Test_y1={rs['combined_test']['y_1']['pr_auc']:.4f} "
                  f"(s24={rs['s24_test']['y_1']['pr_auc']:.4f}, s27={rs['s27_test']['y_1']['pr_auc']:.4f})", flush=True)
        multiseed[cname] = {
            "runs": runs,
            "agg": {
                "val_y1_mean": round(float(np.mean([r["val_y1_pr_auc"] for r in runs])), 4),
                "val_y1_std": round(float(np.std([r["val_y1_pr_auc"] for r in runs])), 4),
                "y05_pr_mean": round(float(np.mean([r["combined_test"]["y_0.5"]["pr_auc"] for r in runs])), 4),
                "y1_pr_mean": round(float(np.mean([r["combined_test"]["y_1"]["pr_auc"] for r in runs])), 4),
                "y1_pr_std": round(float(np.std([r["combined_test"]["y_1"]["pr_auc"] for r in runs])), 4),
                "s24_y1_mean": round(float(np.mean([r["s24_test"]["y_1"]["pr_auc"] for r in runs])), 4),
                "s27_y1_mean": round(float(np.mean([r["s27_test"]["y_1"]["pr_auc"] for r in runs])), 4),
                "fa_per_min_mean": round(float(np.mean([r["handoff"]["fa_per_min"] for r in runs])), 2),
                "ece_mean": round(float(np.mean([r["combined_test"]["y_1"]["ece"] for r in runs])), 4),
            },
        }

    atomic_write_json({"seed0_runs": seed0, "multiseed": multiseed}, OUT_DIR / "stage_d_summary.json")
    print(f"Saved {OUT_DIR / 'stage_d_summary.json'}")


if __name__ == "__main__":
    main()
