"""Phase 24 Controlled Experiments 4B & 5:
- Exp 4B (Phase G): 2D LiDAR Architectures (BEV CNN-GRU, Polar CNN-GRU, PointNet-GRU, Causal BEV CNN-TCN,
  BEV Spatial-Temporal Attention) + s24 vs s27 Failure & Moving-Corridor Analysis.
- Exp 5 (Phase F): Camera Pre-Blockage Small/Distant Vehicle & ByteTrack vs DeepSORT Audit + Camera Sequence Ablation.

Strict Validation-only Platt calibration, threshold selection, and handoff FA/min reporting.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import cv2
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
from geosense.data.phase24_features import VISION_P24_EXTRA_COLS, enrich_vision_temporal_continuity
from geosense.data.real_dataset import SCENARIO_ARCHIVE_MAP, discover_source
from geosense.data.real_features import REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig, simulate_handoff
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import BEVSpatialAttention2DLidar, masked_bce_with_options
from geosense.models.sensor_encoders import (
    BEVRangeCNN2DLidar,
    PointNet2DLidar,
    PolarCNN2DLidar,
    SensorTemporalPredictor,
)
from geosense.models.trainer import TrainConfig, build_arrays, ece, fit, predict_proba
from geosense.perception.byte_tracker import ByteTracker
from geosense.perception.detector import Detection
from geosense.perception.tracking import DeepSORTTracker

ROOT = Path(__file__).resolve().parents[1]
CACHE_L2D = ROOT / "data/features/real_data/lidar2d_cache"
PROC_DIR = ROOT / "data/processed/real_data"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
OUT_DIR = ROOT / "results/real_data/phase24/exp4b_5"
T_SEQ = 10

VISION_V2 = VISION_FEATS + [
    "vis_flow_consistency", "trk_center_ax", "trk_center_ay",
    "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm",
]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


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


def _build_l2d_windows(sids: list[int], key: str):
    xs, ys, meta_sid, ep_info = [], [], [], {}
    for sid in sids:
        z = np.load(CACHE_L2D / f"s{sid:02d}_lidar2d.npz")
        episodes = pd.read_pickle(PROC_DIR / f"scenario{sid}_episodes.pkl")
        df_sub = pd.concat(_pick_episodes(episodes, max_rows=15000), ignore_index=True)
        ep_info[sid] = (df_sub, z)
        ep, arr, blk, y = z["ep_codes"], z[key], z["blocked"], z["y"]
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
                meta_sid.append(np.full(int(keep.sum()), sid, dtype=np.int32))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(meta_sid, axis=0), ep_info


def _fit_platt_3h(zv: np.ndarray, yv: np.ndarray) -> dict:
    a, b = [], []
    for h in range(3):
        m = ~np.isnan(yv[:, h])
        if len(np.unique(yv[m, h])) < 2:
            a.append(1.0); b.append(0.0); continue
        lr = LogisticRegression(C=1e4).fit(zv[m, h : h + 1], yv[m, h].astype(int))
        a.append(float(lr.coef_[0, 0])); b.append(float(lr.intercept_[0]))
    return {"a": a, "b": b}


def _apply_platt(z: np.ndarray, cal: dict) -> np.ndarray:
    zs = z * np.asarray(cal["a"]) + np.asarray(cal["b"])
    return 1.0 / (1.0 + np.exp(-np.clip(zs, -40.0, 40.0)))


def _eval_3h(y_true: np.ndarray, probs: np.ndarray, thrs: list[float]) -> dict:
    out = {}
    for h, hc in enumerate(REAL_HORIZON_COLS):
        m = ~np.isnan(y_true[:, h])
        yy = y_true[m, h].astype(int)
        pp = np.clip(probs[m, h].astype(float), 1e-7, 1.0 - 1e-7)
        thr = float(thrs[h])
        pred = (pp >= thr).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(yy, pred, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
        out[hc] = {
            "n": int(m.sum()), "pos": int(yy.sum()), "threshold": thr,
            "pr_auc": round(float(average_precision_score(yy, pp)), 4),
            "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
            "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
            "ece": round(float(ece(yy, pp)), 4), "brier": round(float(brier_score_loss(yy, pp)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
    out["mean_pr_auc"] = round(float(np.mean([out[hc]["pr_auc"] for hc in REAL_HORIZON_COLS])), 4)
    return out


def _eval_l2d_handoff(model, cal: dict, ep_info: dict, key: str, thr_ho: float, device: str) -> dict:
    out = {}
    all_s, tot_dur = [], 0.0
    for sid, (df_sub, z) in ep_info.items():
        ep_codes, arr, blk = z["ep_codes"], z[key], z["blocked"]
        sims, dur_s = [], 0.0
        for c in np.unique(ep_codes):
            idx = np.flatnonzero(ep_codes == c)
            df_ep = df_sub.iloc[idx]
            if len(idx) <= 30 or not df_ep["t_sec"].notna().all():
                continue
            w = sliding_window_view(arr[idx], T_SEQ, axis=0)
            perm = [0, w.ndim - 1] + list(range(1, w.ndim - 1))
            w = np.transpose(w, perm).astype(np.float32)
            with torch.no_grad():
                zs = np.concatenate([model(torch.as_tensor(w[i : i + 256], device=device)).float().cpu().numpy() for i in range(0, len(w), 256)])
            probs = _apply_platt(zs, cal)
            risk = np.zeros(len(idx))
            risk[T_SEQ - 1 :] = probs.max(axis=1)
            risk[blk[idx] == 1] = 0.0
            sim = simulate_handoff(df_ep["t_sec"].to_numpy(), risk, (blk[idx] == 1).astype(bool), HandoffConfig(risk_threshold=thr_ho))
            sims.append(sim); all_s.append(sim)
            dur_s += float(df_ep["t_sec"].iloc[-1] - df_ep["t_sec"].iloc[0]) / 60.0
        tot_dur += dur_s
        n_ev = sum(s["n_events"] for s in sims); det = sum(s["n_success"] + s["n_late"] for s in sims); fa = sum(s["false_alarms"] for s in sims)
        out[f"s{sid}"] = {"n_events": n_ev, "det_rate": round(det / max(n_ev, 1), 4), "fa_per_min": round(fa / max(dur_s, 1e-9), 2)}
    n_ev = sum(s["n_events"] for s in all_s); det = sum(s["n_success"] + s["n_late"] for s in all_s); fa = sum(s["false_alarms"] for s in all_s)
    out["combined"] = {"n_events": n_ev, "det_rate": round(det / max(n_ev, 1), 4), "fa_per_min": round(fa / max(tot_dur, 1e-9), 2)}
    return out


def _run_l2d_experiment(name: str, key: str, ctor_fn, lr: float = 1.5e-3, wd: float = 1e-4, epochs: int = 18, seed: int = 0, device: str = "cuda") -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    Xtr, Ytr, _, _ = _build_l2d_windows([25, 26, 29], key)
    Xva, Yva, _, va_ep = _build_l2d_windows([28], key)
    Xte, Yte, te_sids, te_ep = _build_l2d_windows([24, 27], key)

    model = ctor_fn().to(device)
    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["best_model"])
        cal = ck["calibration"]
        thrs = ck["val_thrs"]
        model.eval()
        with torch.no_grad():
            zv = np.concatenate([model(torch.as_tensor(Xva[i : i + 256], device=device)).float().cpu().numpy() for i in range(0, len(Xva), 256)])
            zte = np.concatenate([model(torch.as_tensor(Xte[i : i + 256], device=device)).float().cpu().numpy() for i in range(0, len(Xte), 256)])
        pv_cal = _apply_platt(zv, cal)
        pte_cal = _apply_platt(zte, cal)
        val_met = _eval_3h(Yva, pv_cal, thrs)
        te_met = _eval_3h(Yte, pte_cal, thrs)
        s24 = _eval_3h(Yte[te_sids == 24], pte_cal[te_sids == 24], thrs)
        s27 = _eval_3h(Yte[te_sids == 27], pte_cal[te_sids == 27], thrs)
        ho = _eval_l2d_handoff(model, cal, te_ep, key, thrs[1], device)
        return {
            "name": name, "key": key, "val_y1_pr_auc": val_met["y_1"]["pr_auc"],
            "val_mean_pr_auc": val_met["mean_pr_auc"], "combined_test": te_met,
            "s24_test": s24, "s27_test": s27, "handoff": ho,
            "elapsed_s": 0.0,
        }
    pw = []
    for h in range(3):
        m = ~np.isnan(Ytr[:, h]); pos = max(float(Ytr[m, h].sum()), 1.0)
        pw.append(float(np.clip((m.sum() - pos) / pos, 1.0, 20.0)))
    pos_w = torch.tensor(pw, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    pre_gpu = (device == "cuda" and Xtr.nbytes < 1_000_000_000)
    xt = torch.as_tensor(Xtr, dtype=torch.float32, device=device if pre_gpu else "cpu")
    yt = torch.as_tensor(Ytr, dtype=torch.float32, device=device if pre_gpu else "cpu")
    xv = torch.as_tensor(Xva, dtype=torch.float32)
    xte = torch.as_tensor(Xte, dtype=torch.float32)
    best_ap, best_st = -1.0, None
    rng = np.random.default_rng(seed)
    bs = 128

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(xt))
        for i in range(0, len(xt), bs):
            idx = torch.as_tensor(perm[i : i + bs], dtype=torch.long, device=xt.device)
            xb = xt[idx] if pre_gpu else xt[idx].to(device)
            yb = yt[idx] if pre_gpu else yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = masked_bce_with_options(model(xb), yb, pos_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        sched.step()

        model.eval()
        with torch.no_grad():
            pv = np.concatenate([torch.sigmoid(model(xv[i : i + 256].to(device)).float()).cpu().numpy() for i in range(0, len(xv), 256)])
            val_ap = float(np.mean([average_precision_score(Yva[~np.isnan(Yva[:, h]), h], pv[~np.isnan(Yva[:, h]), h]) for h in range(3)]))
            if val_ap > best_ap:
                best_ap = val_ap
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_st:
        model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        zv = np.concatenate([model(xv[i : i + 256].to(device)).float().cpu().numpy() for i in range(0, len(xv), 256)])
        zte = np.concatenate([model(xte[i : i + 256].to(device)).float().cpu().numpy() for i in range(0, len(xte), 256)])
    cal = _fit_platt_3h(zv, Yva)
    pv_cal = _apply_platt(zv, cal)
    pte_cal = _apply_platt(zte, cal)

    thrs = []
    for h in range(3):
        mv = ~np.isnan(Yva[:, h]); yyv, ppv = Yva[mv, h].astype(int), pv_cal[mv, h]
        bf, bt = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > bf:
                bf, bt = float(f1), float(t)
        thrs.append(bt)

    val_met = _eval_3h(Yva, pv_cal, thrs)
    te_met = _eval_3h(Yte, pte_cal, thrs)
    s24 = _eval_3h(Yte[te_sids == 24], pte_cal[te_sids == 24], thrs)
    s27 = _eval_3h(Yte[te_sids == 27], pte_cal[te_sids == 27], thrs)
    ho = _eval_l2d_handoff(model, cal, te_ep, key, thrs[1], device)

    buf = io.BytesIO()
    torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs}, buf)
    atomic_write_bytes(buf.getvalue(), OUT_DIR / f"{name}_s{seed}.pt")

    return {
        "name": name, "key": key, "val_y1_pr_auc": val_met["y_1"]["pr_auc"],
        "val_mean_pr_auc": val_met["mean_pr_auc"], "combined_test": te_met,
        "s24_test": s24, "s27_test": s27, "handoff": ho,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _audit_camera_detector_preblockage(device: str) -> dict:
    """Part 5A: Measure YOLO+Tracker missed detections & track fragmentation in pre-blockage [0, 1.0s] on s20 Val."""
    from ultralytics import YOLO
    eps20 = pd.read_pickle(PROC_DIR / "scenario20_episodes.pkl")
    # Pick episode with richest positive events; extract 1200 frames spanning multiple blockage events
    ep = max(eps20, key=lambda e: int((e["y_1"] == 1).sum()))
    pos_idx = np.flatnonzero(ep["y_1"].to_numpy() == 1)
    i0 = max(0, int(pos_idx[0]) - 150)
    sub = ep.iloc[i0 : i0 + 1200].reset_index(drop=True)

    imgs = []
    with discover_source(20, ROOT / "data/extracted", ROOT / "data/raw") as src:
        for p in sub["rgb_path"].tolist():
            raw = src.read_bytes(p)
            buf = np.frombuffer(raw, dtype=np.uint8) if raw else None
            im = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_2) if buf is not None else None
            imgs.append(im if im is not None else np.zeros((270, 480, 3), dtype=np.uint8))

    y_pre1 = ((sub["blocked"] == 0) & (sub["y_1"] == 1)).to_numpy()
    y_pre05 = ((sub["blocked"] == 0) & (sub["y_0.5"] == 1)).to_numpy()
    wpath = ROOT / "artifacts/yolo/yolov8n.pt"
    yolo = YOLO(str(wpath) if wpath.exists() else "yolov8n.pt")
    TRAFFIC = [0, 1, 2, 3, 5, 7]

    rows = []
    for imgsz, conf, trk_kind in (
        (416, 0.25, "deepsort"),
        (416, 0.15, "bytetrack"),
        (640, 0.15, "bytetrack"),
    ):
        preds = []
        for b in range(0, len(imgs), 32):
            preds.extend(yolo.predict(imgs[b : b + 32], imgsz=imgsz, conf=conf, classes=TRAFFIC, device=0 if device == "cuda" else "cpu", verbose=False))
        trk = DeepSORTTracker(max_age=15, min_hits=2) if trk_kind == "deepsort" else ByteTracker(high_thresh=max(conf, 0.25), low_thresh=0.08, max_age=15, min_hits=1)

        has_det, has_trk, has_vel, occ_scores = [], [], [], []
        seen_ids = set()
        prev_c = {}
        for r in preds:
            dets = []
            max_occ = 0.0
            if r.boxes is not None and len(r.boxes) > 0:
                H, W = r.orig_shape
                for b, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                    nx1, ny1, nx2, ny2 = b[0] / W, b[1] / H, b[2] / W, b[3] / H
                    dets.append(Detection((nx1, ny1, nx2, ny2), float(cf), int(cl)))
                    ix = max(0.0, min(nx2, 0.65) - max(nx1, 0.35))
                    max_occ = max(max_occ, ix / max(nx2 - nx1, 1e-6))
            has_det.append(len(dets) > 0)
            occ_scores.append(max_occ)
            trs = trk.update(dets) if trk_kind == "deepsort" else trk.update(dets)[0]
            has_trk.append(len(trs) > 0)
            any_v = False
            new_c = {}
            for t in trs:
                seen_ids.add(t.track_id)
                cx = 0.5 * (t.box[0] + t.box[2])
                new_c[t.track_id] = cx
                if t.track_id in prev_c:
                    any_v = True
            prev_c = new_c
            has_vel.append(any_v)

        hd, ht, hv, occ = np.array(has_det), np.array(has_trk), np.array(has_vel), np.array(occ_scores)
        rows.append({
            "imgsz": imgsz, "conf": conf, "tracker": trk_kind, "n_frames": len(imgs),
            "pre1s_n": int(y_pre1.sum()),
            "pre1s_det_recall": round(float(hd[y_pre1].mean()), 4),
            "pre05s_det_recall": round(float(hd[y_pre05].mean()), 4),
            "pre1s_active_track_rate": round(float(ht[y_pre1].mean()), 4),
            "pre1s_nonzero_vel_rate": round(float(hv[y_pre1].mean()), 4),
            "unique_track_ids": len(seen_ids),
            "track_continuity": round(float(ht.sum() / max(len(seen_ids), 1)), 2),
            "raw_center_occ_ap_y1": round(float(average_precision_score(y_pre1.astype(int), occ)), 4),
        })
    return {"s20_subsample_rows": len(imgs), "configs": rows}


def _eval_camera_sequence_models(device: str) -> list[dict]:
    """Part 5B: Camera-only sequence ablation on MM6 (VISION_V2 vs VISION_P24 continuity & heads)."""
    tr_v2 = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_v2 = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_v2 = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")

    # Apply strictly causal VISION_P24 continuity + time-normalized rates, then Train-only standardization!
    tr_p = [enrich_vision_temporal_continuity(ep) for ep in tr_v2]
    va_p = [enrich_vision_temporal_continuity(ep) for ep in va_v2]
    te_p = [enrich_vision_temporal_continuity(ep) for ep in te_v2]

    df_tr = pd.concat(tr_p, ignore_index=True)
    m_ok = (df_tr["cam_ok"] > 0.5).to_numpy()
    stats = {}
    for c in VISION_P24_EXTRA_COLS:
        v = df_tr.loc[m_ok, c].to_numpy(np.float64)
        mu, sd = float(v.mean()), float(v.std())
        stats[c] = (mu, sd if sd > 1e-6 else 1.0)

    def _norm(eps):
        out = []
        for ep in eps:
            g = ep.copy()
            ok = g["cam_ok"].to_numpy(np.float32)
            for c, (mu, sd) in stats.items():
                g[c] = np.clip(((g[c].to_numpy(np.float32) - mu) / sd) * ok, -8.0, 8.0).astype(np.float32)
            out.append(g)
        return out

    tr_n, va_n, te_n = _norm(tr_p), _norm(va_p), _norm(te_p)
    VIS_P24 = VISION_V2 + list(VISION_P24_EXTRA_COLS)

    configs = [
        ("cam_v2_gru_base", VISION_V2, "concat", "gru", 48, 1.5e-3, 1e-4, 0.0),
        ("cam_p24_gru", VIS_P24, "concat", "gru", 48, 1.5e-3, 2e-4, 0.0),
        ("cam_p24_tcn", VIS_P24, "concat", "tcn", 48, 1.5e-3, 3e-4, 0.0),
        ("cam_p24_transformer", VIS_P24, "concat", "tf_enc", 48, 1.0e-3, 3e-4, 0.0),
        ("cam_p24_gru_foc1", VIS_P24, "concat", "gru", 48, 1.2e-3, 3e-4, 1.0),
    ]
    res = []
    for name, cols, fus, hd, d, lr, wd, foc in configs:
        _set_seed(0)
        md = {"vision": cols}
        av = {"vision": "cam_ok"}
        tr_d = build_arrays(tr_n, md, T=T_SEQ, label_cols=REAL_HORIZON_COLS, avail_cols=av)
        va_d = build_arrays(va_n, md, T=T_SEQ, label_cols=REAL_HORIZON_COLS, avail_cols=av)
        te_d = build_arrays(te_n, md, T=T_SEQ, label_cols=REAL_HORIZON_COLS, avail_cols=av)
        mdl = FusionTemporalModel({"vision": len(cols)}, fusion=fus, head=hd, d=d, n_horizons=3)
        cfg = TrainConfig(epochs=12, batch_size=512, lr=lr, weight_decay=wd, patience=3, modality_dropout=0.0, seed=0, use_amp=(device == "cuda"), use_scheduler=True, focal_gamma=foc)
        fit(mdl, tr_d, va_d, cfg, ckpt_path=OUT_DIR / f"{name}_s0.pt", device=device)
        pv = predict_proba(mdl, va_d, device=device, batch_size=512)
        thrs = []
        for h in range(3):
            mv = ~np.isnan(va_d["y"][:, h]); yyv, ppv = va_d["y"][mv, h].astype(int), pv[mv, h]
            bf, bt = -1.0, 0.5
            for t in np.linspace(0.10, 0.85, 16):
                _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
                if f1 > bf:
                    bf, bt = float(f1), float(t)
            thrs.append(bt)
        val_m = _eval_3h(va_d["y"], pv, thrs)
        pte = predict_proba(mdl, te_d, device=device, batch_size=512)
        te_m = _eval_3h(te_d["y"], pte, thrs)
        te_sc = {}
        for sid in (21, 24):
            eps_s = [ep for ep in te_n if int(ep["scenario_id"].iloc[0]) == sid]
            sd = build_arrays(eps_s, md, T=T_SEQ, label_cols=REAL_HORIZON_COLS, avail_cols=av)
            te_sc[f"s{sid}"] = _eval_3h(sd["y"], predict_proba(mdl, sd, device=device, batch_size=512), thrs)
        res.append({"name": name, "n_feats": len(cols), "val_y1_pr_auc": val_m["y_1"]["pr_auc"], "val_mean_pr_auc": val_m["mean_pr_auc"], "test_metrics": te_m, "per_scenario_test": te_sc})
        print(f"  [CAM {name:20s}] Val_y1={val_m['y_1']['pr_auc']:.4f} | Test_y1={te_m['y_1']['pr_auc']:.4f} (s21={te_sc['s21']['y_1']['pr_auc']:.4f}, s24={te_sc['s24']['y_1']['pr_auc']:.4f})", flush=True)
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=== EXPERIMENT 4B (Phase G): 2D LIDAR ARCHITECTURES & s24 vs s27 ===", flush=True)
    l2d_specs = [
        ("l2d_bev_cnn_gru", "bev", lambda: SensorTemporalPredictor(BEVRangeCNN2DLidar(2, 64), 64, 3, "gru"), 1.5e-3, 1e-4),
        ("l2d_polar_cnn_gru", "polar", lambda: SensorTemporalPredictor(PolarCNN2DLidar(2, 64), 64, 3, "gru"), 1.5e-3, 1e-4),
        ("l2d_pointnet_gru", "pts", lambda: SensorTemporalPredictor(PointNet2DLidar(4, 64), 64, 3, "gru"), 1.5e-3, 1e-4),
        ("l2d_bev_cnn_tcn", "bev", lambda: SensorTemporalPredictor(BEVRangeCNN2DLidar(2, 64), 64, 3, "tcn"), 1.2e-3, 2e-4),
        ("l2d_bev_attn_gru", "bev", lambda: SensorTemporalPredictor(BEVSpatialAttention2DLidar(2, 64, dropout=0.15), 64, 3, "gru"), 1.2e-3, 2e-4),
        ("l2d_bev_attn_xfmr", "bev", lambda: SensorTemporalPredictor(BEVSpatialAttention2DLidar(2, 64, dropout=0.15), 64, 3, "tf_enc"), 1.0e-3, 3e-4),
    ]
    l2d_res = []
    for name, key, ctor, lr, wd in l2d_specs:
        r = _run_l2d_experiment(name, key, ctor, lr=lr, wd=wd, epochs=18, seed=0, device=device)
        l2d_res.append(r)
        print(
            f"  [L2D {name:20s}] Val_y1={r['val_y1_pr_auc']:.4f} | Test_y1={r['combined_test']['y_1']['pr_auc']:.4f} "
            f"(s24={r['s24_test']['y_1']['pr_auc']:.4f}, s27={r['s27_test']['y_1']['pr_auc']:.4f}) "
            f"ECE={r['combined_test']['y_1']['ece']:.4f} FA/min={r['handoff']['combined']['fa_per_min']}",
            flush=True,
        )

    print("\n=== EXPERIMENT 5A (Phase F): CAMERA PRE-BLOCKAGE DETECTOR/TRACKER AUDIT ===", flush=True)
    cam_det_audit = _audit_camera_detector_preblockage(device)
    print(json.dumps(cam_det_audit, indent=2), flush=True)

    print("\n=== EXPERIMENT 5B (Phase F): CAMERA SEQUENCE REPRESENTATION ABLATION ===", flush=True)
    cam_seq_res = _eval_camera_sequence_models(device)

    atomic_write_json(
        {"exp4b_lidar2d": l2d_res, "exp5a_camera_preblockage_audit": cam_det_audit, "exp5b_camera_seq": cam_seq_res},
        OUT_DIR / "exp4b_5_summary.json",
    )
    print(f"Saved {OUT_DIR / 'exp4b_5_summary.json'}")


if __name__ == "__main__":
    main()
