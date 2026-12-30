"""Phase 22F/G/H — Reproducible, Calibrated, Checkpointed 2D LiDAR Benchmark (s24-29).

Fixes all Phase 21 audit findings in scripts/run_lidar2d_benchmark.py:
- Deterministic seeding BEFORE model instantiation + cudnn.deterministic=True
- Validation-only Platt scaling (fixing severe s24 ECE=0.5661 miscalibration)
- Saves every model .pt checkpoint + Platt calibration + raw test predictions (.npz)
- Multi-seed (0, 1, 2) evaluation of BEV vs Polar CNN with block-bootstrap 95% CIs
- Reports s24 and s27 separately & combined, confusion matrices, event detection, FA/min, lead-times
- Verifies exact checkpoint reload reproducibility (max_abs_diff == 0.0)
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
from geosense.models.sensor_encoders import (
    BEVRangeCNN2DLidar,
    PointNet2DLidar,
    PolarCNN2DLidar,
    SensorTemporalPredictor,
)
from geosense.models.temporal import GRUHead
from geosense.models.trainer import _masked_bce, ece

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data/features/real_data/lidar2d_cache"
PROC_DIR = ROOT / "data/processed/real_data"
OUT_DIR = ROOT / "results/real_data/phase22/lidar2d"
T_SEQ = 10


class HandcraftedGRU(torch.nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.proj = torch.nn.Linear(d_in, 64)
        self.head = GRUHead(64, 3)

    def forward(self, x):
        return self.head(torch.nn.functional.gelu(self.proj(x)))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _build_windows_with_meta(sids: list[int], key: str):
    xs, ys, meta_sid, ep_info = [], [], [], {}
    for sid in sids:
        z = np.load(CACHE_DIR / f"s{sid:02d}_lidar2d.npz")
        episodes = pd.read_pickle(PROC_DIR / f"scenario{sid}_episodes.pkl")
        picked = _pick_episodes(episodes, max_rows=15000)
        df_sub = pd.concat(picked, ignore_index=True)
        assert len(df_sub) == len(z["blocked"])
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


def _fit_platt_3h(z_val: np.ndarray, y_val: np.ndarray) -> dict:
    a, b = [], []
    for h in range(z_val.shape[1]):
        m = ~np.isnan(y_val[:, h])
        if len(np.unique(y_val[m, h])) < 2:
            a.append(1.0); b.append(0.0); continue
        lr = LogisticRegression(C=1e4).fit(z_val[m, h : h + 1], y_val[m, h].astype(int))
        a.append(float(lr.coef_[0, 0])); b.append(float(lr.intercept_[0]))
    return {"a": a, "b": b}


def _apply_platt(z: np.ndarray, cal: dict) -> np.ndarray:
    zs = z * np.asarray(cal["a"]) + np.asarray(cal["b"])
    return 1.0 / (1.0 + np.exp(-np.clip(zs, -40.0, 40.0)))


def _detailed_metrics(y_true: np.ndarray, probs: np.ndarray, thrs: list[float]) -> dict:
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
            "n": int(m.sum()), "pos": int(yy.sum()), "prevalence": round(float(yy.mean()), 6),
            "threshold": thr,
            "pr_auc": round(float(average_precision_score(yy, pp)), 4),
            "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
            "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
            "ece": round(float(ece(yy, pp)), 4), "brier": round(float(brier_score_loss(yy, pp)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
    return out


def _block_bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, n_blocks: int = 20, n_boot: int = 300, seed: int = 42) -> dict:
    """Contiguous temporal block bootstrap CI (respects temporal autocorrelation in continuous sensor recordings)."""
    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(len(y_true)), n_blocks)
    aps, aucs = [], []
    for _ in range(n_boot):
        picked = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[b] for b in picked])
        yy = y_true[idx]
        if len(np.unique(yy)) < 2:
            continue
        pp = probs[idx]
        aps.append(average_precision_score(yy, pp))
        aucs.append(roc_auc_score(yy, pp))
    return {
        "method": f"contiguous_block_bootstrap_{n_blocks}_blocks",
        "n_boot": n_boot,
        "pr_auc_mean": round(float(np.mean(aps)), 4),
        "pr_auc_ci95": [round(float(np.percentile(aps, 2.5)), 4), round(float(np.percentile(aps, 97.5)), 4)],
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
        "roc_auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
    }


def _eval_event_handoff_lidar2d(model, cal: dict, ep_info: dict, data_key: str, val_thr_cost: float, device: str) -> dict:
    out = {}
    all_sims, all_dur_min = [], 0.0
    for sid, (df_sub, z) in ep_info.items():
        ep_codes, arr, blk = z["ep_codes"], z[data_key], z["blocked"]
        scen_sims, scen_dur = [], 0.0
        for c in np.unique(ep_codes):
            idx = np.flatnonzero(ep_codes == c)
            if len(idx) <= 30:
                continue
            df_ep = df_sub.iloc[idx]
            if not (df_ep["t_sec"].notna().all() and np.all(np.diff(df_ep["t_sec"].to_numpy()) > 0)):
                continue
            w = sliding_window_view(arr[idx], T_SEQ, axis=0)
            perm = [0, w.ndim - 1] + list(range(1, w.ndim - 1))
            w = np.transpose(w, perm).astype(np.float32)
            with torch.no_grad():
                logits = np.concatenate([
                    model(torch.as_tensor(w[i : i + 256]).to(device)).float().cpu().numpy()
                    for i in range(0, len(w), 256)
                ])
            probs = _apply_platt(logits, cal)
            risk = np.zeros(len(idx))
            risk[T_SEQ - 1 :] = probs.max(axis=1)
            risk[blk[idx] == 1] = 0.0
            sim = simulate_handoff(df_ep["t_sec"].to_numpy(), risk, (blk[idx] == 1).astype(bool), HandoffConfig(risk_threshold=val_thr_cost))
            scen_sims.append(sim); all_sims.append(sim)
            dur = float(df_ep["t_sec"].iloc[-1] - df_ep["t_sec"].iloc[0]) / 60.0
            scen_dur += dur; all_dur_min += dur

        out[f"s{sid}"] = _agg_sims(scen_sims, scen_dur)
    out["combined"] = _agg_sims(all_sims, all_dur_min)
    return out


def _agg_sims(sims: list[dict], dur_min: float) -> dict:
    keys = ("n_events", "n_success", "n_late", "n_missed", "n_censored", "n_triggers", "false_alarms", "reactive_outage_s", "proactive_outage_s")
    agg = {k: sum(s[k] for s in sims) for k in keys}
    det = agg["n_success"] + agg["n_late"]
    agg["duration_min"] = round(dur_min, 3)
    agg["event_detection_rate"] = round(det / max(agg["n_events"], 1), 4)
    agg["fa_per_min"] = round(agg["false_alarms"] / max(dur_min, 1e-9), 2)
    agg["outage_reduction_pct"] = round(100.0 * (agg["reactive_outage_s"] - agg["proactive_outage_s"]) / max(agg["reactive_outage_s"], 1e-9), 2)
    leads = [e["lead_time_s"] for s in sims for e in s["events"] if e["lead_time_s"] is not None]
    if leads:
        a = np.asarray(leads, float)
        agg["lead_time_s"] = {
            "min": round(float(a.min()), 4), "p10": round(float(np.percentile(a, 10)), 4),
            "median": round(float(np.median(a)), 4), "mean": round(float(a.mean()), 4),
            "p90": round(float(np.percentile(a, 90)), 4), "max": round(float(a.max()), 4),
        }
    return agg


def train_eval_2d_seeded(name: str, ctor_fn, key: str, Xtr, Ytr, Xva, Yva, Xte, Yte, te_sids, te_ep_info, va_ep_info, seed: int, epochs: int = 18, batch_size: int = 128, device: str = "cuda") -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.default_rng(seed)
    model = ctor_fn().to(device)

    pw = []
    for h in range(3):
        m = ~np.isnan(Ytr[:, h]); pos = max(float(Ytr[m, h].sum()), 1.0)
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
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(xt))
        for i in range(0, len(xt), batch_size):
            idx = torch.as_tensor(perm[i : i + batch_size], dtype=torch.long)
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = _masked_bce(model(xb), yb, pos_w)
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

    # Validation-only Platt scaling & threshold tuning
    cal = _fit_platt_3h(zv, Yva)
    pv_cal = _apply_platt(zv, cal)
    pte_cal = _apply_platt(zte, cal)

    thrs = []
    for h in range(3):
        mv = ~np.isnan(Yva[:, h]); yyv, ppv = Yva[mv, h].astype(int), pv_cal[mv, h]
        best_f1, thr = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1, thr = float(f1), float(t)
        thrs.append(thr)

    # Save checkpoint & raw predictions cleanly (atomic write avoids partial zip corruption)
    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    pred_p = OUT_DIR / f"{name}_s{seed}_test_preds.npz"
    buf = io.BytesIO()
    torch.save({"best_model": best_st, "calibration": cal, "val_thresholds": thrs, "seed": seed, "val_mean_ap": best_ap}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)
    buf_npz = io.BytesIO()
    np.savez_compressed(buf_npz, y_true=Yte, probs=pte_cal, raw_logits=zte, scenario_id=te_sids)
    atomic_write_bytes(buf_npz.getvalue(), pred_p)

    # Verify exact checkpoint reload reproduction!
    m_re = ctor_fn().to(device)
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    m_re.load_state_dict(ck["best_model"]); m_re.eval()
    with torch.no_grad():
        zte_re = np.concatenate([m_re(xte[i : i + 256].to(device)).float().cpu().numpy() for i in range(0, len(xte), 256)])
    pte_re = _apply_platt(zte_re, ck["calibration"])
    repro_diff = float(np.max(np.abs(pte_re - pte_cal)))

    # Tune handoff threshold strictly on val_s=[28]
    va_df_s28, z28 = va_ep_info[28]
    best_ho_t, best_red = 0.5, -1e9
    ho_per_t = {}
    ep28 = z28["ep_codes"]
    arr28 = z28[key]
    blk28 = z28["blocked"]
    w28_risk = None
    for c in np.unique(ep28):
        idx = np.flatnonzero(ep28 == c)
        w = sliding_window_view(arr28[idx], T_SEQ, axis=0)
        w = np.transpose(w, [0, w.ndim - 1] + list(range(1, w.ndim - 1))).astype(np.float32)
        with torch.no_grad():
            l28 = np.concatenate([model(torch.as_tensor(w[i : i + 256]).to(device)).float().cpu().numpy() for i in range(0, len(w), 256)])
        r28 = np.zeros(len(idx)); r28[T_SEQ - 1 :] = _apply_platt(l28, cal).max(axis=1); r28[blk28[idx] == 1] = 0.0
        w28_risk = (va_df_s28.iloc[idx]["t_sec"].to_numpy(), r28, (blk28[idx] == 1).astype(bool))
    if w28_risk is not None:
        for t in np.arange(0.15, 0.85, 0.05):
            red = simulate_handoff(w28_risk[0], w28_risk[1], w28_risk[2], HandoffConfig(risk_threshold=float(t)))["outage_reduction_s"]
            if red > best_red:
                best_red, best_ho_t = red, float(t)

    ev_handoff = _eval_event_handoff_lidar2d(model, cal, te_ep_info, key, best_ho_t, device)
    m_comb = _detailed_metrics(Yte, pte_cal, thrs)
    m_s24 = _detailed_metrics(Yte[te_sids == 24], pte_cal[te_sids == 24], thrs)
    m_s27 = _detailed_metrics(Yte[te_sids == 27], pte_cal[te_sids == 27], thrs)
    m1 = ~np.isnan(Yte[:, 1])
    boot_y1 = _block_bootstrap_ci(Yte[m1, 1].astype(int), pte_cal[m1, 1], n_blocks=20, n_boot=300, seed=42)

    return {
        "name": name, "seed": seed, "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "val_mean_ap": round(best_ap, 4),
        "platt_cal": cal, "val_thresholds": thrs, "val_handoff_thr": round(best_ho_t, 2),
        "checkpoint": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": _sha256(ckpt_p),
        "predictions_file": str(pred_p.relative_to(ROOT)).replace("\\", "/"),
        "reload_max_abs_diff": repro_diff,
        "combined_test": m_comb,
        "per_scenario_test": {"s24": m_s24, "s27": m_s27},
        "block_bootstrap_ci95_y1": boot_y1,
        "event_level_handoff": ev_handoff,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True

    train_s, val_s, test_s = [25, 26, 29], [28], [24, 27]

    Xf_tr, Y_tr, _, _ = _build_windows_with_meta(train_s, "feats")
    Xf_va, Y_va, _, va_ep = _build_windows_with_meta(val_s, "feats")
    Xf_te, Y_te, te_sids, te_ep = _build_windows_with_meta(test_s, "feats")
    mu = Xf_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.where(Xf_tr.std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, Xf_tr.std(axis=(0, 1), keepdims=True))
    Xf_tr, Xf_va, Xf_te = (Xf_tr - mu) / sd, (Xf_va - mu) / sd, (Xf_te - mu) / sd

    Xp_tr, _, _, _ = _build_windows_with_meta(train_s, "polar")
    Xp_va, _, _, _ = _build_windows_with_meta(val_s, "polar")
    Xp_te, _, _, _ = _build_windows_with_meta(test_s, "polar")

    Xb_tr, _, _, _ = _build_windows_with_meta(train_s, "bev")
    Xb_va, _, _, _ = _build_windows_with_meta(val_s, "bev")
    Xb_te, _, _, _ = _build_windows_with_meta(test_s, "bev")

    Xpt_tr, _, _, _ = _build_windows_with_meta(train_s, "pts")
    Xpt_va, _, _, _ = _build_windows_with_meta(val_s, "pts")
    Xpt_te, _, _, _ = _build_windows_with_meta(test_s, "pts")

    # Save norm stats for handcrafted if needed
    ctors = {
        "lidar2d_handcrafted_gru": ("feats", lambda: HandcraftedGRU(Xf_tr.shape[-1]), (Xf_tr, Xf_va, Xf_te)),
        "lidar2d_polar_cnn_gru": ("polar", lambda: SensorTemporalPredictor(PolarCNN2DLidar(2, 64), 64, 3, "gru"), (Xp_tr, Xp_va, Xp_te)),
        "lidar2d_bev_cnn_gru": ("bev", lambda: SensorTemporalPredictor(BEVRangeCNN2DLidar(2, 64), 64, 3, "gru"), (Xb_tr, Xb_va, Xb_te)),
        "lidar2d_pointnet_gru": ("pts", lambda: SensorTemporalPredictor(PointNet2DLidar(4, 64), 64, 3, "gru"), (Xpt_tr, Xpt_va, Xpt_te)),
        "lidar2d_polar_cnn_tcn": ("polar", lambda: SensorTemporalPredictor(PolarCNN2DLidar(2, 64), 64, 3, "tcn"), (Xp_tr, Xp_va, Xp_te)),
    }

    single_seed = {}
    for mname, (key, ctor, (xtr, xva, xte)) in ctors.items():
        r = train_eval_2d_seeded(mname, ctor, key, xtr, Y_tr, xva, Y_va, xte, Y_te, te_sids, te_ep, va_ep, seed=0, epochs=18, device=device)
        single_seed[mname] = r
        print(
            f"[P22-L2D s0] {mname:24s} | Val={r['val_mean_ap']:.4f} | "
            f"Comb y1={r['combined_test']['y_1']['pr_auc']:.4f} (s24={r['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}, s27={r['per_scenario_test']['s27']['y_1']['pr_auc']:.4f}) "
            f"ECE={r['combined_test']['y_1']['ece']:.4f} | diff={r['reload_max_abs_diff']:.1e}",
            flush=True,
        )

    # Multi-seed (0, 1, 2) on top spatial models: BEV CNN-GRU and Polar CNN-GRU
    multi_seed = {}
    for mname in ("lidar2d_bev_cnn_gru", "lidar2d_polar_cnn_gru"):
        key, ctor, (xtr, xva, xte) = ctors[mname]
        runs = [single_seed[mname]] + [
            train_eval_2d_seeded(mname, ctor, key, xtr, Y_tr, xva, Y_va, xte, Y_te, te_sids, te_ep, va_ep, seed=sd, epochs=18, device=device)
            for sd in (1, 2)
        ]
        agg = {}
        for hc in REAL_HORIZON_COLS:
            aps = [x["combined_test"][hc]["pr_auc"] for x in runs]
            aucs = [x["combined_test"][hc]["roc_auc"] for x in runs]
            f1s = [x["combined_test"][hc]["f1"] for x in runs]
            aps_24 = [x["per_scenario_test"]["s24"][hc]["pr_auc"] for x in runs]
            aps_27 = [x["per_scenario_test"]["s27"][hc]["pr_auc"] for x in runs]
            agg[hc] = {
                "combined_pr_auc_mean": round(float(np.mean(aps)), 4), "combined_pr_auc_std": round(float(np.std(aps)), 4),
                "combined_roc_auc_mean": round(float(np.mean(aucs)), 4), "combined_roc_auc_std": round(float(np.std(aucs)), 4),
                "combined_f1_mean": round(float(np.mean(f1s)), 4), "combined_f1_std": round(float(np.std(f1s)), 4),
                "s24_pr_auc_mean": round(float(np.mean(aps_24)), 4), "s24_pr_auc_std": round(float(np.std(aps_24)), 4),
                "s27_pr_auc_mean": round(float(np.mean(aps_27)), 4), "s27_pr_auc_std": round(float(np.std(aps_27)), 4),
            }
        multi_seed[mname] = {"seeds": runs, "agg_3seed": agg}

    out = {"device": device, "splits": {"train": train_s, "val": val_s, "test": test_s}, "seed0_all": single_seed, "multi_seed_top2": multi_seed}
    atomic_write_json(out, OUT_DIR / "phase22_lidar2d_summary.json")
    print(f"Saved {OUT_DIR / 'phase22_lidar2d_summary.json'}")


if __name__ == "__main__":
    main()
