"""Phase 25 Stage C (Part 5): MM6 Camera-Only Optimization + Onset vs Traffic-Density Audit.

1. Compares on full MM6 ([17,25]->[20,28]->[21,24]) strictly by Val PR-AUC:
   - cam_p24_tfenc_ref       (Phase 24 retained: VISION_P24 + tf_enc)
   - cam_p25_feat_tfenc      (Feature isolation: VISION_P25_ALL + tf_enc)
   - cam_p25_tcn             (VISION_P25_ALL + TCN)
   - cam_p25_cnn_gru         (VISION_P25_ALL + CNN-GRU)
   - cam_p25_ms_attn         (MultiScaleCameraNet k=1,3,5 + compact Attention)
   - cam_p25_ms_res_tcn      (MultiScaleCameraNet k=1,3,5 + ResDilatedTCN)
2. Evaluates Onset vs Static Traffic Density diagnostic on Val & Test (comparing model against
   pure traffic density baselines `yolo_n_det`/`yolo_veh_cnt` on frames where dets exist).
3. Runs chronological held-out s21 subsample DeepSORT vs ByteTrack downstream blockage-AP test.
4. Verifies Validation-selected winner across 3 seeds (0, 1, 2).
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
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
from geosense.data.phase24_features import VISION_P24_EXTRA_COLS
from geosense.data.phase25_features import VISION_P25_ALL_EXTRA_COLS, enrich_vision_p25_features
from geosense.data.real_dataset import discover_source
from geosense.data.real_features import REAL_HORIZON_COLS, VISION_FEATS
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import masked_bce_with_options
from geosense.models.phase25_models import MultiScaleCameraNet
from geosense.models.trainer import build_arrays, ece
from geosense.perception.byte_tracker import ByteTracker
from geosense.perception.detector import Detection
from geosense.perception.tracking import DeepSORTTracker

ROOT = Path(__file__).resolve().parents[1]
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
PROC_DIR = ROOT / "data/processed/real_data"
OUT_DIR = ROOT / "results/real_data/phase25/stage_c_camera"
T_WIN = 10

VISION_V2 = VISION_FEATS + [
    "vis_flow_consistency", "trk_center_ax", "trk_center_ay",
    "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm",
]
VISION_P24 = VISION_V2 + list(VISION_P24_EXTRA_COLS)
VISION_P25 = VISION_V2 + list(VISION_P25_ALL_EXTRA_COLS)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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


def _train_cam_one(
    name: str, ctor_fn, cols: list[str],
    tr_eps, va_eps, te_eps, sc_eps: dict[int, list[pd.DataFrame]],
    is_fusion_wrapper: bool, lr: float = 1.0e-3, wd: float = 3e-4,
    epochs: int = 14, batch_size: int = 512, seed: int = 0, device: str = "cuda",
) -> tuple[dict, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    _set_seed(seed)
    md = {"vision": cols}
    av = {"vision": "cam_ok"}
    tr_d = build_arrays(tr_eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=av)
    va_d = build_arrays(va_eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=av)
    te_d = build_arrays(te_eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=av)
    sc_d = {sid: build_arrays(eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=av) for sid, eps in sc_eps.items()}

    mdl = ctor_fn(len(cols)).to(device)
    y_tr = tr_d["y"]
    pw = [float(np.clip(((~np.isnan(y_tr[:, h])).sum() - max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0)) / max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
    pos_w = torch.tensor(pw, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    tr_x = torch.as_tensor(tr_d["x"]["vision"], dtype=torch.float32, device=device)
    tr_av = torch.as_tensor(tr_d["avail"], dtype=torch.float32, device=device)
    tr_y = torch.as_tensor(tr_d["y"], dtype=torch.float32, device=device)

    def _fwd(xb, ab):
        return mdl({"vision": xb}, ab) if is_fusion_wrapper else mdl(xb)

    def _pred(dd):
        mdl.eval(); zs = []
        with torch.no_grad():
            for i in range(0, len(dd["y"]), 512):
                xb = torch.as_tensor(dd["x"]["vision"][i : i + 512], dtype=torch.float32, device=device)
                ab = torch.as_tensor(dd["avail"][i : i + 512], dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(_fwd(xb, ab).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    best_ap, best_st, bad = -1.0, None, 0
    rng = np.random.default_rng(seed)
    n_tr = len(y_tr)
    for _ in range(epochs):
        mdl.train()
        perm = torch.as_tensor(rng.permutation(n_tr), dtype=torch.long, device=device)
        for i in range(0, n_tr, batch_size):
            it = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = masked_bce_with_options(_fwd(tr_x[it], tr_av[it]), tr_y[it], pos_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        sched.step()
        zv = _pred(va_d)
        pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
        vap = float(np.mean([average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, h]), h], pv[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]))
        if vap > best_ap:
            best_ap = vap; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= 4:
                break

    if best_st:
        mdl.load_state_dict(best_st)
    zv = _pred(va_d)
    a, b = [], []
    for h in range(3):
        mv = ~np.isnan(va_d["y"][:, h])
        lr_c = LogisticRegression(C=1e4).fit(zv[mv, h : h + 1], va_d["y"][mv, h].astype(int))
        a.append(float(lr_c.coef_[0, 0])); b.append(float(lr_c.intercept_[0]))
    cal = {"a": a, "b": b}
    def _pl(z): return 1.0 / (1.0 + np.exp(-np.clip(z * np.asarray(cal["a"]) + np.asarray(cal["b"]), -40.0, 40.0)))
    pv_cal = _pl(zv)
    thrs = []
    for h in range(3):
        mv = ~np.isnan(va_d["y"][:, h]); yyv, ppv = va_d["y"][mv, h].astype(int), pv_cal[mv, h]
        bf, bt = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > bf: bf, bt = float(f1), float(t)
        thrs.append(bt)

    val_m = _eval_3h(va_d["y"], pv_cal, thrs)
    pte = _pl(_pred(te_d))
    te_m = _eval_3h(te_d["y"], pte, thrs)
    per_sc = {f"s{sid}": _eval_3h(sd_d["y"], _pl(_pred(sd_d)), thrs) for sid, sd_d in sc_d.items()}

    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    m_re = ctor_fn(len(cols)).to(device)
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    m_re.load_state_dict(ck["best_model"]); m_re.eval()
    zs_re = []
    with torch.no_grad():
        for i in range(0, len(te_d["y"]), 512):
            xb = torch.as_tensor(te_d["x"]["vision"][i : i + 512], dtype=torch.float32, device=device)
            ab = torch.as_tensor(te_d["avail"][i : i + 512], dtype=torch.float32, device=device)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                zs_re.append((m_re({"vision": xb}, ab) if is_fusion_wrapper else m_re(xb)).float().cpu().numpy())
    re_diff = float(np.max(np.abs(_pl(np.concatenate(zs_re)) - pte)))

    pred_p = OUT_DIR / f"{name}_s{seed}_test_preds.npz"
    buf_p = io.BytesIO(); np.savez_compressed(buf_p, y_true=te_d["y"], probs=pte)
    atomic_write_bytes(buf_p.getvalue(), pred_p)

    return {
        "name": name, "seed": seed, "n_feats": len(cols),
        "val_y05_pr_auc": val_m["y_0.5"]["pr_auc"], "val_y1_pr_auc": val_m["y_1"]["pr_auc"], "val_mean_pr_auc": val_m["mean_pr_auc"],
        "val_metrics": val_m, "test_metrics": te_m, "per_scenario_test": per_sc,
        "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ckpt_p),
        "reload_diff": re_diff, "elapsed_s": round(time.perf_counter() - t0, 2),
    }, te_d["y"], pte


def _onset_vs_traffic_density_check(va_eps, te_eps, val_y_probs=None, te_y=None, te_probs=None) -> dict:
    """Test whether camera predictions separate impending blockage onset from simple traffic presence."""
    # Evaluate raw traffic density baseline `yolo_n_det` & `yolo_center_occ` vs trained model ONLY on frames where vehicles are present (yolo_n_det > 0)
    df_te = pd.concat(te_eps, ignore_index=True)
    # Build aligned indices matching build_arrays order
    ys_all, det_all, occ_all = [], [], []
    for ep in te_eps:
        if len(ep) < T_WIN:
            continue
        blk = ep["blocked"].to_numpy()[T_WIN - 1 :]
        y = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)[T_WIN - 1 :]
        keep = (blk == 0) & ~np.isnan(y).all(axis=1)
        if keep.any():
            ys_all.append(y[keep])
            det_all.append(ep["yolo_n_det"].to_numpy(np.float32)[T_WIN - 1 :][keep])
            occ_all.append(ep["yolo_center_occ"].to_numpy(np.float32)[T_WIN - 1 :][keep])
    y_mat = np.concatenate(ys_all, axis=0)
    det_v = np.concatenate(det_all, axis=0)
    occ_v = np.concatenate(occ_all, axis=0)
    m1 = ~np.isnan(y_mat[:, 1])
    yy = y_mat[m1, 1].astype(int)
    pp = te_probs[m1, 1]
    # Note: features in te_eps are z-scored, so min det means no detections (~min value)
    has_vehicle = det_v[m1] > (det_v[m1].min() + 1e-4)
    return {
        "all_test_y1_model_ap": round(float(average_precision_score(yy, pp)), 4),
        "all_test_y1_det_density_ap": round(float(average_precision_score(yy, det_v[m1])), 4),
        "all_test_y1_center_occ_ap": round(float(average_precision_score(yy, occ_v[m1])), 4),
        "vehicles_present_only_n": int(has_vehicle.sum()),
        "vehicles_present_only_pos_pct": round(float(100 * yy[has_vehicle].mean()), 2),
        "vehicles_present_only_model_ap": round(float(average_precision_score(yy[has_vehicle], pp[has_vehicle])), 4),
        "vehicles_present_only_det_density_ap": round(float(average_precision_score(yy[has_vehicle], det_v[m1][has_vehicle])), 4),
        "vehicles_present_only_center_occ_ap": round(float(average_precision_score(yy[has_vehicle], occ_v[m1][has_vehicle])), 4),
    }


def _s21_downstream_tracker_ablation(device: str) -> dict:
    """Chronological 3,000-frame s21 downstream comparison of DeepSORT(416,0.25) vs ByteTrack(416,0.15)."""
    from ultralytics import YOLO
    eps21 = pd.read_pickle(PROC_DIR / "scenario21_episodes.pkl")
    sub = eps21[0].iloc[:3000].reset_index(drop=True)
    imgs = []
    with discover_source(21, ROOT / "data/extracted", ROOT / "data/raw") as src:
        for p in sub["rgb_path"].tolist():
            raw = src.read_bytes(p)
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_COLOR_2) if raw else None
            imgs.append(im if im is not None else np.zeros((270, 480, 3), dtype=np.uint8))

    yolo = YOLO(str(ROOT / "artifacts/yolo/yolov8n.pt"))
    y1 = sub["y_1"].to_numpy(float)
    blk = sub["blocked"].to_numpy(float)
    res = []
    for imgsz, conf, kind in ((416, 0.25, "deepsort"), (416, 0.15, "bytetrack")):
        preds = []
        for b in range(0, len(imgs), 32):
            preds.extend(yolo.predict(imgs[b : b + 32], imgsz=imgsz, conf=conf, classes=[0, 1, 2, 3, 5, 7], device=0 if device == "cuda" else "cpu", verbose=False))
        trk = DeepSORTTracker(max_age=15, min_hits=2) if kind == "deepsort" else ByteTracker(high_thresh=0.25, low_thresh=0.08, max_age=15, min_hits=1)
        feats = np.zeros((len(imgs), 7), dtype=np.float32)
        prev_c = {}
        for i, r in enumerate(preds):
            dets = []; max_occ = 0.0; min_cd = 1.0
            if r.boxes is not None and len(r.boxes) > 0:
                H, W = r.orig_shape
                for bx, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                    nx1, ny1, nx2, ny2 = bx[0]/W, bx[1]/H, bx[2]/W, bx[3]/H
                    dets.append(Detection((nx1, ny1, nx2, ny2), float(cf), int(cl)))
                    cd = abs(0.5*(nx1+nx2) - 0.5); min_cd = min(min_cd, cd)
                    ix = max(0.0, min(nx2, 0.65) - max(nx1, 0.35))
                    max_occ = max(max_occ, ix / max(nx2 - nx1, 1e-6))
            trs = trk.update(dets) if kind == "deepsort" else trk.update(dets)[0]
            c_vx, best_cd = 0.0, 1e9; nc = {}
            for t in trs:
                cx = 0.5*(t.box[0]+t.box[2]); nc[t.track_id] = cx
                if t.track_id in prev_c and abs(cx-0.5) < best_cd:
                    best_cd = abs(cx-0.5); c_vx = abs(cx - prev_c[t.track_id])
            prev_c = nc
            feats[i] = [len(dets)/10.0, max_occ, 1.0 - min_cd, len(trs)/10.0, c_vx, 1.0 if len(trs) else 0.0, 1.0 if c_vx > 1e-6 else 0.0]

        # Chronological 50/50 split Logistic/MLP scoring
        from sklearn.linear_model import LogisticRegression
        m_tr = (np.arange(len(imgs)) < 1500) & (blk == 0) & np.isfinite(y1)
        m_te = (np.arange(len(imgs)) >= 1500) & (blk == 0) & np.isfinite(y1)
        clf = LogisticRegression(class_weight="balanced", max_iter=300).fit(feats[m_tr], y1[m_tr].astype(int))
        p_te = clf.predict_proba(feats[m_te])[:, 1]
        res.append({
            "tracker": kind, "conf": conf, "n_test": int(m_te.sum()),
            "active_track_rate": round(float(feats[:, 5].mean()), 4),
            "nonzero_vel_rate": round(float(feats[:, 6].mean()), 4),
            "chronological_s21_downstream_ap": round(float(average_precision_score(y1[m_te].astype(int), p_te)), 4),
        })
    return {"s21_subsample_frames": len(imgs), "results": res}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr_r = [enrich_vision_p25_features(e) for e in pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")]
    va_r = [enrich_vision_p25_features(e) for e in pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")]
    te_r = [enrich_vision_p25_features(e) for e in pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")]

    df_tr = pd.concat(tr_r, ignore_index=True)
    m_ok = (df_tr["cam_ok"] > 0.5).to_numpy()
    stats = {c: (float(df_tr.loc[m_ok, c].mean()), max(float(df_tr.loc[m_ok, c].std()), 1e-6)) for c in VISION_P25_ALL_EXTRA_COLS}
    def _nrm(eps):
        res = []
        for ep in eps:
            g = ep.copy(); ok = g["cam_ok"].to_numpy(np.float32)
            for c, (mu, sd) in stats.items():
                g[c] = np.clip(np.nan_to_num(((g[c].to_numpy(np.float32) - mu) / sd) * ok, 0.0), -8.0, 8.0).astype(np.float32)
            res.append(g)
        return res
    tr_n, va_n, te_n = _nrm(tr_r), _nrm(va_r), _nrm(te_r)
    sc_n = {sid: [ep for ep in te_n if int(ep["scenario_id"].iloc[0]) == sid] for sid in (21, 24)}

    candidates = [
        ("cam_p24_tfenc_ref", VISION_P24, lambda din: FusionTemporalModel({"vision": din}, "concat", "tf_enc", d=48, n_horizons=3), True, 1.0e-3),
        ("cam_p25_feat_tfenc", VISION_P25, lambda din: FusionTemporalModel({"vision": din}, "concat", "tf_enc", d=48, n_horizons=3), True, 1.0e-3),
        ("cam_p25_tcn", VISION_P25, lambda din: FusionTemporalModel({"vision": din}, "concat", "tcn", d=48, n_horizons=3), True, 1.2e-3),
        ("cam_p25_cnn_gru", VISION_P25, lambda din: FusionTemporalModel({"vision": din}, "concat", "cnn_gru", d=48, n_horizons=3), True, 1.2e-3),
        ("cam_p25_ms_attn", VISION_P25, lambda din: MultiScaleCameraNet(din, d=48, head_kind="attn", dropout=0.2), False, 1.0e-3),
        ("cam_p25_ms_res_tcn", VISION_P25, lambda din: MultiScaleCameraNet(din, d=48, head_kind="res_tcn", dropout=0.2), False, 1.0e-3),
    ]

    print("=== STAGE C: MM6 CAMERA-ONLY SEED-0 SCREENING ===", flush=True)
    seed0 = []
    best_te = None
    for name, cols, ctor, is_fw, lr in candidates:
        r, yt, pt = _train_cam_one(name, ctor, cols, tr_n, va_n, te_n, sc_n, is_fw, lr=lr, wd=3e-4, epochs=14, batch_size=512, seed=0, device=device)
        seed0.append(r)
        if best_te is None or r["val_mean_pr_auc"] > best_te[0]:
            best_te = (r["val_mean_pr_auc"], r, yt, pt)
        m1 = r["test_metrics"]["y_1"]
        print(f"  [{name:22s}] Val(mean={r['val_mean_pr_auc']:.4f}, y1={r['val_y1_pr_auc']:.4f}) | "
              f"Test(y05={r['test_metrics']['y_0.5']['pr_auc']:.4f}, y1={m1['pr_auc']:.4f}, F1={m1['f1']:.4f}, ECE={m1['ece']:.4f}, "
              f"s21={r['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, s24={r['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}) [{r['elapsed_s']}s]", flush=True)

    best = max(seed0, key=lambda r: (r["val_mean_pr_auc"], r["val_y1_pr_auc"]))
    print(f"\n>>> Stage C Val Winner: {best['name']} (Val mean={best['val_mean_pr_auc']:.4f}, y1={best['val_y1_pr_auc']:.4f}) <<<", flush=True)
    density_diag = _onset_vs_traffic_density_check(va_n, te_n, te_y=best_te[2], te_probs=best_te[3])
    print("Onset vs Traffic Density Diagnostic:", json.dumps(density_diag, indent=2), flush=True)

    print("\n=== CHRONOLOGICAL s21 SUBSAMPLE: DEEPSORT vs BYTETRACK DOWNSTREAM AP ===", flush=True)
    trk_ab = _s21_downstream_tracker_ablation(device)
    print(json.dumps(trk_ab, indent=2), flush=True)

    # 3-Seed confirmation of Stage C Val Winner
    cmap = {c[0]: c for c in candidates}
    _, cols, ctor, is_fw, lr = cmap[best["name"]]
    w_runs = [best]
    for sd in (1, 2):
        rs, _, _ = _train_cam_one(best["name"], ctor, cols, tr_n, va_n, te_n, sc_n, is_fw, lr=lr, wd=3e-4, epochs=14, batch_size=512, seed=sd, device=device)
        w_runs.append(rs)
        print(f"  [Winner {best['name']} s{sd}] Val_y1={rs['val_y1_pr_auc']:.4f} | Test_y1={rs['test_metrics']['y_1']['pr_auc']:.4f} (ECE={rs['test_metrics']['y_1']['ece']:.4f})", flush=True)

    agg = {
        hc: {
            "pr_auc_mean": round(float(np.mean([r["test_metrics"][hc]["pr_auc"] for r in w_runs])), 4),
            "pr_auc_std": round(float(np.std([r["test_metrics"][hc]["pr_auc"] for r in w_runs])), 4),
            "roc_auc_mean": round(float(np.mean([r["test_metrics"][hc]["roc_auc"] for r in w_runs])), 4),
            "f1_mean": round(float(np.mean([r["test_metrics"][hc]["f1"] for r in w_runs])), 4),
            "ece_mean": round(float(np.mean([r["test_metrics"][hc]["ece"] for r in w_runs])), 4),
        }
        for hc in REAL_HORIZON_COLS
    }
    agg["val_mean_pr_auc"] = round(float(np.mean([r["val_mean_pr_auc"] for r in w_runs])), 4)
    agg["val_y1_mean"] = round(float(np.mean([r["val_y1_pr_auc"] for r in w_runs])), 4)

    atomic_write_json({"seed0_runs": seed0, "winner_name": best["name"], "winner_3seed_runs": w_runs, "winner_3seed_agg": agg, "onset_vs_density": density_diag, "s21_tracker_ablation": trk_ab}, OUT_DIR / "stage_c_summary.json")
    print(f"Saved {OUT_DIR / 'stage_c_summary.json'}")


if __name__ == "__main__":
    main()
