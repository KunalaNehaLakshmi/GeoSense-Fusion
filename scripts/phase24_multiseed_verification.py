"""Phase 24 Step J: Multi-Seed Confirmation (seeds 0, 1, 2) for All Validation-Selected Finalists.

Tracks verified across 3 seeds with SHA256, reload max_abs_diff == 0.0, 20-block bootstrap 95% CIs,
per-scenario breakdown (s21, s24, s27), ECE, Brier, and handoff FA/min:
1. MM6 Multimodal: mm6_p24_bal25_gpszero (MOD_V2 + zeroed static GPS + ClassBalancedBatchSampler(0.25))
2. MM6 Camera-Only: cam_p24_transformer (VISION_V2 + VISION_P24_EXTRA + tf_enc)
3. ALL11 Power-Only 64-Beam: all11_pwr64_hybrid_tcn (Power64HybridPredictor cnn+tcn+eng17)
4. ALL11 Sensor Fusion: all11_p24_l2d_pwr64_bal25 (LiDAR2D + Power64 + No Static GPS + Bal25)
5. LiDAR2D Spatial Attn Check: l2d_bev_attn_gru (3 seeds vs preserved Phase 22 BEV CNN-GRU 0.7397)
"""
from __future__ import annotations

import gc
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
from geosense.data.phase24_features import (
    POWER64_ENG_COLS,
    VISION_P24_EXTRA_COLS,
    compute_causal_power64,
    compute_episode_dt_s,
    enrich_vision_temporal_continuity,
)
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig, simulate_handoff
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import (
    BEVSpatialAttention2DLidar,
    ClassBalancedBatchSampler,
    Power64HybridPredictor,
    masked_bce_with_options,
)
from geosense.models.sensor_encoders import SensorTemporalPredictor
from geosense.models.trainer import TrainConfig, _window_availability, build_arrays, ece, fit, predict_proba

ROOT = Path(__file__).resolve().parents[1]
P64_CACHE = ROOT / "results/real_data/phase24/power64_cache"
L2D_CACHE = ROOT / "data/features/real_data/lidar2d_cache"
PROC_DIR = ROOT / "data/processed/real_data"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
OUT_DIR = ROOT / "results/real_data/phase24/finalists"
T_WIN = 10
SEEDS = (0, 1, 2)

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]
MOD_V2 = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _block_bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, n_blocks: int = 20, n_boot: int = 300, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(len(y_true)), n_blocks)
    aps, aucs = [], []
    for _ in range(n_boot):
        idx = np.concatenate([blocks[b] for b in rng.integers(0, n_blocks, size=n_blocks)])
        yy = y_true[idx]
        if len(np.unique(yy)) < 2:
            continue
        pp = probs[idx]
        aps.append(average_precision_score(yy, pp))
        aucs.append(roc_auc_score(yy, pp))
    return {
        "pr_auc_mean": round(float(np.mean(aps)), 4),
        "pr_auc_ci95": [round(float(np.percentile(aps, 2.5)), 4), round(float(np.percentile(aps, 97.5)), 4)],
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
        "roc_auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
    }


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
    out["mean_roc_auc"] = round(float(np.mean([out[hc]["roc_auc"] for hc in REAL_HORIZON_COLS])), 4)
    return out


def _fit_platt_and_thrs(zv: np.ndarray, yv: np.ndarray) -> tuple[dict, list[float]]:
    a, b = [], []
    for h in range(3):
        mv = ~np.isnan(yv[:, h])
        lr = LogisticRegression(C=1e4).fit(zv[mv, h : h + 1], yv[mv, h].astype(int))
        a.append(float(lr.coef_[0, 0])); b.append(float(lr.intercept_[0]))
    cal = {"a": a, "b": b}
    zs = zv * np.asarray(a) + np.asarray(b)
    pv = 1.0 / (1.0 + np.exp(-np.clip(zs, -40.0, 40.0)))
    thrs = []
    for h in range(3):
        mv = ~np.isnan(yv[:, h]); yyv, ppv = yv[mv, h].astype(int), pv[mv, h]
        bf, bt = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > bf:
                bf, bt = float(f1), float(t)
        thrs.append(bt)
    return cal, thrs


def _apply_platt(z: np.ndarray, cal: dict) -> np.ndarray:
    zs = z * np.asarray(cal["a"]) + np.asarray(cal["b"])
    return 1.0 / (1.0 + np.exp(-np.clip(zs, -40.0, 40.0)))


def _agg_3seeds(runs: list[dict], scen_keys: tuple[str, ...]) -> dict:
    agg = {}
    for hc in REAL_HORIZON_COLS:
        aps = [r["test_metrics"][hc]["pr_auc"] for r in runs]
        aucs = [r["test_metrics"][hc]["roc_auc"] for r in runs]
        f1s = [r["test_metrics"][hc]["f1"] for r in runs]
        eces = [r["test_metrics"][hc]["ece"] for r in runs]
        d = {
            "pr_auc_mean": round(float(np.mean(aps)), 4), "pr_auc_std": round(float(np.std(aps)), 4),
            "roc_auc_mean": round(float(np.mean(aucs)), 4), "roc_auc_std": round(float(np.std(aucs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4),
            "ece_mean": round(float(np.mean(eces)), 4),
        }
        for sk in scen_keys:
            saps = [r["per_scenario_test"][sk][hc]["pr_auc"] for r in runs]
            d[f"{sk}_pr_auc_mean"] = round(float(np.mean(saps)), 4)
            d[f"{sk}_pr_auc_std"] = round(float(np.std(saps)), 4)
        agg[hc] = d
    vaps = [r["val_y1_pr_auc"] for r in runs]
    agg["val_y1_mean"] = round(float(np.mean(vaps)), 4)
    agg["val_y1_std"] = round(float(np.std(vaps)), 4)
    if "handoff_test" in runs[0] and "fa_per_min" in runs[0]["handoff_test"]:
        fas = [r["handoff_test"]["fa_per_min"] for r in runs]
        agg["fa_per_min_mean"] = round(float(np.mean(fas)), 2)
    return agg


def _run_fusion_bal25_3seed(tag: str, mod_dict: dict, tr_eps, va_eps, te_eps, fusion: str, head: str, epochs: int, batch_size: int, lr: float, wd: float, mod_drop: float, device: str) -> dict:
    tr_d = build_arrays(tr_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    va_d = build_arrays(va_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    te_d = build_arrays(te_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    te_sc_map = {}
    for ep in te_eps:
        te_sc_map.setdefault(int(ep["scenario_id"].iloc[0]), []).append(ep)
    te_sc_d = {sid: build_arrays(eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for sid, eps in te_sc_map.items()}

    names = list(mod_dict.keys())
    runs = []
    for sd in SEEDS:
        _set_seed(sd)
        mdl = FusionTemporalModel({m: len(c) for m, c in mod_dict.items()}, fusion=fusion, head=head, d=48, n_horizons=3, dropout=0.15).to(device)
        pos_w = torch.ones(3, dtype=torch.float32, device=device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        tr_x = {m: torch.as_tensor(tr_d["x"][m], dtype=torch.float32) for m in names}
        tr_av = torch.as_tensor(tr_d["avail"], dtype=torch.float32)
        tr_y = torch.as_tensor(tr_d["y"], dtype=torch.float32)
        sampler = ClassBalancedBatchSampler(tr_d["y"], batch_size=batch_size, pos_frac=0.25, seed=sd)

        best_ap, best_st, bad = -1.0, None, 0
        for _ in range(epochs):
            mdl.train()
            for idx in sampler:
                idx_t = torch.as_tensor(idx, dtype=torch.long)
                xb = {m: tr_x[m][idx_t].to(device) for m in names}
                ab = tr_av[idx_t].to(device)
                if mod_drop > 0.0 and len(names) > 1:
                    km = (torch.rand(len(idx_t), len(names), device=device) >= mod_drop).to(ab.dtype)
                    any_a = ab.sum(dim=2, keepdim=True) > 0
                    ab_d = ab * km.unsqueeze(1)
                    ab = torch.where((ab_d.sum(dim=2, keepdim=True) > 0) | (~any_a), ab_d, ab)
                yb = tr_y[idx_t].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    loss = masked_bce_with_options(mdl(xb, ab), yb, pos_w)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            sched.step()

            mdl.eval()
            zs = []
            with torch.no_grad():
                for i in range(0, len(va_d["y"]), 512):
                    xb = {m: torch.as_tensor(va_d["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names}
                    ab = torch.as_tensor(va_d["avail"][i : i + 512], dtype=torch.float32, device=device)
                    zs.append(mdl(xb, ab).float().cpu().numpy())
            pv = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate(zs), -40.0, 40.0)))
            vap = float(np.mean([average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, h]), h], pv[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]))
            if vap > best_ap:
                best_ap = vap; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}; bad = 0
            else:
                bad += 1
                if bad >= 4:
                    break

        if best_st:
            mdl.load_state_dict(best_st)
        mdl.eval()

        def _logits(dd):
            outs = []
            with torch.no_grad():
                for i in range(0, len(dd["y"]), 512):
                    xb = {m: torch.as_tensor(dd["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names}
                    ab = torch.as_tensor(dd["avail"][i : i + 512], dtype=torch.float32, device=device)
                    outs.append(mdl(xb, ab).float().cpu().numpy())
            return np.concatenate(outs, axis=0)

        zv = _logits(va_d)
        cal, thrs = _fit_platt_and_thrs(zv, va_d["y"])
        pv_cal = _apply_platt(zv, cal)
        pte_cal = _apply_platt(_logits(te_d), cal)
        val_m = _eval_3h(va_d["y"], pv_cal, thrs)
        te_m = _eval_3h(te_d["y"], pte_cal, thrs)
        per_sc = {f"s{sid}": _eval_3h(sd_d["y"], _apply_platt(_logits(sd_d), cal), thrs) for sid, sd_d in te_sc_d.items()}

        # Handoff FA/min
        te_valid = [ep for ep in te_eps if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]
        sims, dur_min = [], 0.0
        for ep in te_valid:
            av = _window_availability(ep, mod_dict, AVAIL_MAP, T_WIN, None)
            xs = {m: sliding_window_view(ep[cols].to_numpy(np.float32), T_WIN, axis=0).transpose(0, 2, 1) * av[:, :, j : j + 1]
                  for j, (m, cols) in enumerate(mod_dict.items())}
            probs = _apply_platt(_logits({"x": xs, "avail": av, "y": np.zeros((len(av), 3))}), cal)
            risk = np.zeros(len(ep)); risk[T_WIN - 1 :] = probs.max(axis=1); risk[ep["blocked"].to_numpy() == 1] = 0.0
            sims.append(simulate_handoff(ep["t_sec"].to_numpy(), risk, (ep["blocked"] == 1).to_numpy(), HandoffConfig(risk_threshold=thrs[1])))
            dur_min += float(ep["t_sec"].iloc[-1] - ep["t_sec"].iloc[0]) / 60.0
        n_ev = sum(s["n_events"] for s in sims); det = sum(s["n_success"] + s["n_late"] for s in sims); fa = sum(s["false_alarms"] for s in sims)
        ho = {"fa_per_min": round(fa / max(dur_min, 1e-9), 2), "det_rate": round(det / max(n_ev, 1), 4)}

        ckpt_p = OUT_DIR / f"{tag}_s{sd}.pt"
        buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs, "seed": sd}, buf)
        atomic_write_bytes(buf.getvalue(), ckpt_p)

        mdl_re = FusionTemporalModel({m: len(c) for m, c in mod_dict.items()}, fusion=fusion, head=head, d=48, n_horizons=3, dropout=0.15).to(device)
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        mdl_re.load_state_dict(ck["best_model"]); mdl_re.eval()
        outs_re = []
        with torch.no_grad():
            for i in range(0, len(te_d["y"]), 512):
                xb = {m: torch.as_tensor(te_d["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names}
                ab = torch.as_tensor(te_d["avail"][i : i + 512], dtype=torch.float32, device=device)
                outs_re.append(mdl_re(xb, ab).float().cpu().numpy())
        re_diff = float(np.max(np.abs(_apply_platt(np.concatenate(outs_re), ck["calibration"]) - pte_cal)))
        m1 = ~np.isnan(te_d["y"][:, 1])
        ci = _block_bootstrap_ci(te_d["y"][m1, 1].astype(int), pte_cal[m1, 1])

        runs.append({
            "seed": sd, "val_y1_pr_auc": val_m["y_1"]["pr_auc"], "test_metrics": te_m,
            "per_scenario_test": per_sc, "handoff_test": ho, "ci95_y1": ci,
            "ckpt_sha256": _sha256(ckpt_p), "reload_max_abs_diff": re_diff,
        })
        print(f"  [{tag} s{sd}] Val_y1={val_m['y_1']['pr_auc']:.4f} | Test_y1={te_m['y_1']['pr_auc']:.4f} "
              f"(ECE={te_m['y_1']['ece']:.4f}, FA/m={ho['fa_per_min']}, diff={re_diff:.1e})", flush=True)
    return {"runs": runs, "agg": _agg_3seeds(runs, tuple(f"s{k}" for k in te_sc_d))}


def _run_cam_tfenc_3seed(tr_eps, va_eps, te_eps, device: str) -> dict:
    tr_p = [enrich_vision_temporal_continuity(ep) for ep in tr_eps]
    va_p = [enrich_vision_temporal_continuity(ep) for ep in va_eps]
    te_p = [enrich_vision_temporal_continuity(ep) for ep in te_eps]
    df_tr = pd.concat(tr_p, ignore_index=True)
    m_ok = (df_tr["cam_ok"] > 0.5).to_numpy()
    stats = {c: (float(df_tr.loc[m_ok, c].mean()), max(float(df_tr.loc[m_ok, c].std()), 1e-6)) for c in VISION_P24_EXTRA_COLS}
    def _nrm(eps):
        res = []
        for ep in eps:
            g = ep.copy(); ok = g["cam_ok"].to_numpy(np.float32)
            for c, (mu, sd) in stats.items():
                g[c] = np.clip(((g[c].to_numpy(np.float32) - mu) / sd) * ok, -8.0, 8.0).astype(np.float32)
            res.append(g)
        return res
    tr_n, va_n, te_n = _nrm(tr_p), _nrm(va_p), _nrm(te_p)
    md = {"vision": VISION_V2 + list(VISION_P24_EXTRA_COLS)}
    av = {"vision": "cam_ok"}
    tr_d = build_arrays(tr_n, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=av)
    va_d = build_arrays(va_n, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=av)
    te_d = build_arrays(te_n, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=av)
    sc_d = {sid: build_arrays([e for e in te_n if int(e["scenario_id"].iloc[0]) == sid], md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=av) for sid in (21, 24)}

    runs = []
    for sd in SEEDS:
        _set_seed(sd)
        mdl = FusionTemporalModel({"vision": len(md["vision"])}, fusion="concat", head="tf_enc", d=48, n_horizons=3)
        ckpt_p = OUT_DIR / f"cam_p24_tfenc_s{sd}.pt"
        cfg = TrainConfig(epochs=14, batch_size=512, lr=1.0e-3, weight_decay=3e-4, patience=4, modality_dropout=0.0, seed=sd, use_amp=(device == "cuda"), use_scheduler=True)
        fit(mdl, tr_d, va_d, cfg, ckpt_path=ckpt_p, device=device)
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
        per_sc = {f"s{sid}": _eval_3h(sd_d["y"], predict_proba(mdl, sd_d, device=device, batch_size=512), thrs) for sid, sd_d in sc_d.items()}
        m1 = ~np.isnan(te_d["y"][:, 1])
        runs.append({"seed": sd, "val_y1_pr_auc": val_m["y_1"]["pr_auc"], "test_metrics": te_m, "per_scenario_test": per_sc,
                     "ci95_y1": _block_bootstrap_ci(te_d["y"][m1, 1].astype(int), pte[m1, 1]), "ckpt_sha256": _sha256(ckpt_p)})
        print(f"  [cam_p24_tfenc s{sd}] Val_y1={val_m['y_1']['pr_auc']:.4f} | Test_y1={te_m['y_1']['pr_auc']:.4f} (s21={per_sc['s21']['y_1']['pr_auc']:.4f}, s24={per_sc['s24']['y_1']['pr_auc']:.4f})", flush=True)
    return {"runs": runs, "agg": _agg_3seeds(runs, ("s21", "s24"))}


def _run_all11_pwr64_hybrid_3seed(tr_eps, va_eps, te_eps, p64_maps, device: str) -> dict:
    from phase24_exp3_power64_and_gps import _prepare_split_indexed, _stage_gpu_dataset
    tr_d, eng_stats = _prepare_split_indexed(tr_eps, p64_maps)
    va_d, _ = _prepare_split_indexed(va_eps, p64_maps, eng_stats)
    te_d, _ = _prepare_split_indexed(te_eps, p64_maps, eng_stats)
    tr_g = _stage_gpu_dataset(tr_d, device)
    va_g = _stage_gpu_dataset(va_d, device)
    te_g = _stage_gpu_dataset(te_d, device)
    offs = torch.arange(-(T_WIN - 1), 1, dtype=torch.long, device=device)

    runs = []
    for sd in SEEDS:
        _set_seed(sd)
        mdl = Power64HybridPredictor("cnn", "tcn", in_beam_ch=3, eng_dim=len(POWER64_ENG_COLS), d=48).to(device)
        y_tr = tr_d["y"]
        pw = [float(np.clip(((~np.isnan(y_tr[:, h])).sum() - max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0)) / max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
        pos_w = torch.tensor(pw, dtype=torch.float32, device=device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        rng = np.random.default_rng(sd)
        n_tr, n_va, n_te = len(y_tr), len(va_d["y"]), len(te_d["y"])

        def _pred(g, n):
            mdl.eval(); zs = []
            with torch.no_grad():
                for i in range(0, n, 1024):
                    it = torch.arange(i, min(i + 1024, n), dtype=torch.long, device=device)
                    wi = g["end_idx"][it].unsqueeze(1) + offs.unsqueeze(0)
                    zs.append(mdl(g["flat_seq64"][wi], g["flat_eng"][wi]).float().cpu().numpy())
            return np.concatenate(zs, axis=0)

        best_ap, best_st, bad = -1.0, None, 0
        for _ in range(8):
            mdl.train()
            perm = torch.as_tensor(rng.permutation(n_tr), dtype=torch.long, device=device)
            for i in range(0, n_tr, 1024):
                it = perm[i : i + 1024]
                wi = tr_g["end_idx"][it].unsqueeze(1) + offs.unsqueeze(0)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    loss = masked_bce_with_options(mdl(tr_g["flat_seq64"][wi], tr_g["flat_eng"][wi]), tr_g["y"][it], pos_w)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            sched.step()
            zv = _pred(va_g, n_va)
            pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
            vap = float(np.mean([average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, h]), h], pv[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]))
            if vap > best_ap:
                best_ap = vap; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}; bad = 0
            else:
                bad += 1
                if bad >= 3:
                    break

        if best_st:
            mdl.load_state_dict(best_st)
        zv = _pred(va_g, n_va)
        cal, thrs = _fit_platt_and_thrs(zv, va_d["y"])
        pv_cal = _apply_platt(zv, cal)
        zte = _pred(te_g, n_te)
        pte_cal = _apply_platt(zte, cal)
        val_m = _eval_3h(va_d["y"], pv_cal, thrs)
        te_m = _eval_3h(te_d["y"], pte_cal, thrs)
        per_sc = {f"s{int(sid)}": _eval_3h(te_d["y"][te_d["sid"] == sid], pte_cal[te_d["sid"] == sid], thrs) for sid in (21, 24, 27)}

        ckpt_p = OUT_DIR / f"all11_pwr64_hybrid_tcn_s{sd}.pt"
        buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs, "seed": sd}, buf)
        atomic_write_bytes(buf.getvalue(), ckpt_p)

        mdl_re = Power64HybridPredictor("cnn", "tcn", in_beam_ch=3, eng_dim=len(POWER64_ENG_COLS), d=48).to(device)
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        mdl_re.load_state_dict(ck["best_model"]); mdl_re.eval()
        zs_re = []
        with torch.no_grad():
            for i in range(0, n_te, 1024):
                it = torch.arange(i, min(i + 1024, n_te), dtype=torch.long, device=device)
                wi = te_g["end_idx"][it].unsqueeze(1) + offs.unsqueeze(0)
                zs_re.append(mdl_re(te_g["flat_seq64"][wi], te_g["flat_eng"][wi]).float().cpu().numpy())
        re_diff = float(np.max(np.abs(_apply_platt(np.concatenate(zs_re), ck["calibration"]) - pte_cal)))
        m1 = ~np.isnan(te_d["y"][:, 1])
        runs.append({
            "seed": sd, "val_y1_pr_auc": val_m["y_1"]["pr_auc"], "test_metrics": te_m,
            "per_scenario_test": per_sc, "ci95_y1": _block_bootstrap_ci(te_d["y"][m1, 1].astype(int), pte_cal[m1, 1]),
            "ckpt_sha256": _sha256(ckpt_p), "reload_max_abs_diff": re_diff,
        })
        print(f"  [all11_pwr64_hybrid_tcn s{sd}] Val_y1={val_m['y_1']['pr_auc']:.4f} | Test_y1={te_m['y_1']['pr_auc']:.4f} "
              f"(s21={per_sc['s21']['y_1']['pr_auc']:.4f}, s24={per_sc['s24']['y_1']['pr_auc']:.4f}, s27={per_sc['s27']['y_1']['pr_auc']:.4f}, diff={re_diff:.1e})", flush=True)

    del tr_g, va_g, te_g
    gc.collect()
    return {"runs": runs, "agg": _agg_3seeds(runs, ("s21", "s24", "s27"))}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load MM6 splits (zero static GPS on MM6 winner track per Exp 4A)
    tr_mm6 = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_mm6 = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_mm6 = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")
    def _zero_gps(eps):
        out = []
        for ep in eps:
            g = ep.copy()
            for c in GPS_FEATS:
                g[c] = 0.0
            g["gps_ok"] = 0.0
            out.append(g)
        return out

    summary = {}
    print("=== 3-SEED CONFIRMATION 1: MM6 Phase 24 Winner (bal25 + zero static GPS) ===", flush=True)
    summary["mm6_p24_bal25_gpszero"] = _run_fusion_bal25_3seed(
        "mm6_p24_bal25_gpszero", MOD_V2, _zero_gps(tr_mm6), _zero_gps(va_mm6), _zero_gps(te_mm6),
        "gated", "tcn", epochs=14, batch_size=256, lr=1.5e-3, wd=1e-4, mod_drop=0.25, device=device,
    )
    atomic_write_json(summary, OUT_DIR / "multiseed_partial.json")

    print("\n=== 3-SEED CONFIRMATION 2: MM6 Camera-Only Transformer Upgrade ===", flush=True)
    summary["cam_p24_tfenc"] = _run_cam_tfenc_3seed(tr_mm6, va_mm6, te_mm6, device)
    atomic_write_json(summary, OUT_DIR / "multiseed_partial.json")

    del tr_mm6, va_mm6, te_mm6; gc.collect()

    print("\n=== 3-SEED CONFIRMATION 3: ALL11 Power-Only 64-Beam Hybrid-TCN ===", flush=True)
    p64_maps = {sid: ({int(s): i for i, s in enumerate(np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["sample_index"].astype(np.int64))},
                      np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["pwr64"])
                for sid in (17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29)}
    tr_11 = pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl")
    va_11 = pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl")
    te_11 = pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl")
    summary["all11_pwr64_hybrid_tcn"] = _run_all11_pwr64_hybrid_3seed(tr_11, va_11, te_11, p64_maps, device)
    atomic_write_json(summary, OUT_DIR / "multiseed_partial.json")

    print("\n=== 3-SEED CONFIRMATION 4: ALL11 Sensor Fusion (LiDAR2D + Power64 + No Static GPS + Bal25) ===", flush=True)
    from phase24_exp6_7_fusion_and_multiseed import _enrich_split_causal
    tr_11_p, _, va_11_p, _, te_11_p, _ = _enrich_split_causal(tr_11, va_11, te_11, p64_maps, add_vision=False, zero_gps=True)
    MOD_11_P24 = {"power": list(POWER64_ENG_COLS), "lidar_2d": LIDAR_FEATS}
    summary["all11_p24_l2d_pwr64_bal25"] = _run_fusion_bal25_3seed(
        "all11_p24_l2d_pwr64_bal25", MOD_11_P24, tr_11_p, va_11_p, te_11_p,
        "gated", "tcn", epochs=10, batch_size=1024, lr=1.5e-3, wd=3e-4, mod_drop=0.15, device=device,
    )
    atomic_write_json(summary, OUT_DIR / "multiseed_partial.json")

    print("\n=== 3-SEED CONFIRMATION 5: LiDAR2D BEV Spatial Attention GRU ===", flush=True)
    from phase24_exp4b_5_lidar2d_and_camera import _run_l2d_experiment
    l2d_runs = []
    for sd in SEEDS:
        r = _run_l2d_experiment("l2d_bev_attn_gru", "bev", lambda: SensorTemporalPredictor(BEVSpatialAttention2DLidar(2, 64, dropout=0.15), 64, 3, "gru"), lr=1.2e-3, wd=2e-4, epochs=18, seed=sd, device=device)
        r["test_metrics"] = r["combined_test"]
        r["per_scenario_test"] = {"s24": r["s24_test"], "s27": r["s27_test"]}
        r["handoff_test"] = r["handoff"]["combined"]
        l2d_runs.append(r)
        print(f"  [l2d_bev_attn_gru s{sd}] Val_y1={r['val_y1_pr_auc']:.4f} | Test_y1={r['combined_test']['y_1']['pr_auc']:.4f} (s24={r['s24_test']['y_1']['pr_auc']:.4f}, s27={r['s27_test']['y_1']['pr_auc']:.4f})", flush=True)
    summary["l2d_bev_attn_gru"] = {"runs": l2d_runs, "agg": _agg_3seeds(l2d_runs, ("s24", "s27"))}

    atomic_write_json(summary, OUT_DIR / "multiseed_final_summary.json")
    print(f"Saved {OUT_DIR / 'multiseed_final_summary.json'}")


if __name__ == "__main__":
    main()
