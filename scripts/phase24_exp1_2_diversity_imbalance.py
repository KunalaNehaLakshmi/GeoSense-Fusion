"""Phase 24 Controlled Experiments 1 & 2:
- Exp 1: Training Data Diversity (2 scenarios [17,25] vs 6 scenarios [17,18,19,25,26,29]) & Stride-1 Overlap Control
- Exp 2: Systematic Class Imbalance Sweep (pos_weight in {10,20,30,35,exact}, focal gamma {0.5,1.5,2.0}, ClassBalancedSampler, HardNegMining)

Strict Validation-only threshold tuning, Platt calibration, and selection ([20, 28]).
Saves all outputs cleanly under results/real_data/phase24/exp1_2/.
"""
from __future__ import annotations

import copy
import io
import json
import sys
import time
from pathlib import Path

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
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig, simulate_handoff
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import ClassBalancedBatchSampler, masked_bce_with_options
from geosense.models.trainer import _window_availability, build_arrays, ece

ROOT = Path(__file__).resolve().parents[1]
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
OUT_DIR = ROOT / "results/real_data/phase24/exp1_2"
T_WIN = 10

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]
MOD_V2 = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
MOD_SENSOR_V1 = {"power": POWER_FEATS, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _predict_logits_and_probs(model, d: dict, device: str, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(d["y"])
    zs = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = {m: torch.as_tensor(d["x"][m][i : i + batch_size], dtype=torch.float32, device=device) for m in model.names}
            ab = torch.as_tensor(d["avail"][i : i + batch_size], dtype=torch.float32, device=device)
            z = model(xb, ab).float().cpu().numpy()
            zs.append(z)
    logits = np.concatenate(zs, axis=0)
    cal = getattr(model, "calibration", None)
    if cal and "a" in cal and "b" in cal:
        z_cal = logits * np.asarray(cal["a"]) + np.asarray(cal["b"])
    else:
        z_cal = logits
    probs = 1.0 / (1.0 + np.exp(-np.clip(z_cal, -40.0, 40.0)))
    return logits, probs


def _fit_platt_val(model, va_d: dict, device: str) -> dict:
    logits, _ = _predict_logits_and_probs(model, va_d, device)
    a, b = [], []
    y = va_d["y"]
    for h in range(y.shape[1]):
        m = ~np.isnan(y[:, h])
        if len(np.unique(y[m, h])) < 2:
            a.append(1.0); b.append(0.0); continue
        lr = LogisticRegression(C=1e4).fit(logits[m, h : h + 1], y[m, h].astype(int))
        a.append(float(lr.coef_[0, 0])); b.append(float(lr.intercept_[0]))
    cal = {"a": a, "b": b}
    model.calibration = cal
    return cal


def _tune_val_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> list[float]:
    thrs = []
    for h in range(y_val.shape[1]):
        m = ~np.isnan(y_val[:, h])
        yy, pp = y_val[m, h].astype(int), p_val[m, h]
        best_f1, best_t = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yy, (pp >= t).astype(int), average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = float(f1), float(t)
        thrs.append(best_t)
    return thrs


def _eval_full(y_true: np.ndarray, probs: np.ndarray, thrs: list[float]) -> dict:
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


def _eval_handoff_fa(model, mod_dict: dict, va_eps: list[pd.DataFrame], te_eps: list[pd.DataFrame], device: str) -> dict:
    va_valid = [ep for ep in va_eps if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]
    te_valid = [ep for ep in te_eps if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]

    def _risk(ep):
        av = _window_availability(ep, mod_dict, AVAIL_MAP, T_WIN, None)
        xs = {m: np.lib.stride_tricks.sliding_window_view(ep[cols].to_numpy(np.float32), T_WIN, axis=0).transpose(0, 2, 1) * av[:, :, j : j + 1]
              for j, (m, cols) in enumerate(mod_dict.items())}
        d_ep = {"x": xs, "y": np.full((len(ep) - T_WIN + 1, 3), np.nan, np.float32), "avail": av}
        _, probs = _predict_logits_and_probs(model, d_ep, device)
        r = np.zeros(len(ep))
        r[T_WIN - 1 :] = probs.max(axis=1)
        r[ep["blocked"].to_numpy() == 1] = 0.0
        return r

    rv = {i: _risk(ep) for i, ep in enumerate(va_valid)}
    rt = {i: _risk(ep) for i, ep in enumerate(te_valid)}
    best_red, best_t = -1e9, 0.5
    for t in np.arange(0.15, 0.90, 0.05):
        red = sum(simulate_handoff(ep["t_sec"].to_numpy(), rv[i], (ep["blocked"] == 1).to_numpy(), HandoffConfig(risk_threshold=float(t)))["outage_reduction_s"]
                  for i, ep in enumerate(va_valid))
        if red > best_red:
            best_red, best_t = red, float(t)

    sims = [simulate_handoff(ep["t_sec"].to_numpy(), rt[i], (ep["blocked"] == 1).to_numpy(), HandoffConfig(risk_threshold=best_t))
            for i, ep in enumerate(te_valid)]
    dur_min = sum(float(ep["t_sec"].iloc[-1] - ep["t_sec"].iloc[0]) for ep in te_valid) / 60.0
    n_ev = sum(s["n_events"] for s in sims)
    det = sum(s["n_success"] + s["n_late"] for s in sims)
    fa = sum(s["false_alarms"] for s in sims)
    reac = sum(s["reactive_outage_s"] for s in sims)
    proac = sum(s["proactive_outage_s"] for s in sims)
    return {
        "val_handoff_thr": round(best_t, 2),
        "n_events": n_ev,
        "event_detection_rate": round(det / max(n_ev, 1), 4),
        "false_alarms": fa,
        "fa_per_min": round(fa / max(dur_min, 1e-9), 2),
        "outage_reduction_pct": round(100.0 * (reac - proac) / max(reac, 1e-9), 2),
    }


def _train_one(
    name: str,
    mod_dict: dict,
    tr_d: dict,
    va_d: dict,
    te_d: dict,
    te_scen_map: dict[int, dict],
    va_eps: list[pd.DataFrame],
    te_eps: list[pd.DataFrame],
    fusion: str = "gated",
    head: str = "tcn",
    d_model: int = 48,
    lr: float = 1.5e-3,
    wd: float = 1e-4,
    dropout: float = 0.25,
    epochs: int = 14,
    batch_size: int = 256,
    pw_mode: str = "cap20",
    focal_gamma: float = 0.0,
    use_balanced_sampler: bool = False,
    hard_neg_topk: float = 0.0,
    train_stride: int = 1,
    seed: int = 0,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)

    # Optionally stride training windows (Exp 1 overlap test)
    if train_stride > 1:
        sl = slice(None, None, train_stride)
        tr_use = {"x": {m: v[sl] for m, v in tr_d["x"].items()}, "y": tr_d["y"][sl], "avail": tr_d["avail"][sl]}
    else:
        tr_use = tr_d

    # Compute pos_weight strictly from training split
    y_tr = tr_use["y"]
    exact_pw = []
    for h in range(y_tr.shape[1]):
        m = ~np.isnan(y_tr[:, h])
        pos = max(float(y_tr[m, h].sum()), 1.0)
        exact_pw.append((m.sum() - pos) / pos)

    if pw_mode == "exact":
        pw_vals = exact_pw
    elif pw_mode.startswith("cap"):
        cap = float(pw_mode.replace("cap", ""))
        pw_vals = [min(v, cap) for v in exact_pw]
    elif pw_mode.startswith("fixed"):
        val = float(pw_mode.replace("fixed", ""))
        pw_vals = [val] * 3
    elif pw_mode == "unit":
        pw_vals = [1.0, 1.0, 1.0]
    else:
        raise ValueError(pw_mode)
    pos_w = torch.tensor(pw_vals, dtype=torch.float32, device=device)

    model = FusionTemporalModel({m: len(c) for m, c in mod_dict.items()}, fusion=fusion, head=head, d=d_model, n_horizons=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    tr_x = {m: torch.as_tensor(tr_use["x"][m], dtype=torch.float32) for m in model.names}
    tr_av = torch.as_tensor(tr_use["avail"], dtype=torch.float32)
    tr_y = torch.as_tensor(tr_use["y"], dtype=torch.float32)

    best_ap, best_st = -1.0, None
    bad = 0
    rng = np.random.default_rng(seed)
    sampler = ClassBalancedBatchSampler(tr_use["y"], batch_size=batch_size, pos_frac=0.25, seed=seed) if use_balanced_sampler else None

    for _ in range(epochs):
        model.train()
        if sampler is not None:
            batch_indices = list(sampler)
        else:
            perm = rng.permutation(len(tr_y))
            batch_indices = [perm[i : i + batch_size] for i in range(0, len(tr_y), batch_size)]

        for idx in batch_indices:
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            xb = {m: tr_x[m][idx_t].to(device) for m in model.names}
            ab = tr_av[idx_t].to(device)
            # Modality dropout only for multi-modality models
            if dropout > 0.0 and len(model.names) > 1:
                keep_mask = (torch.rand(len(idx_t), len(model.names), device=device) >= dropout).to(ab.dtype)
                # Ensure at least 1 modality stays active if originally available
                any_avail = (ab.sum(dim=2, keepdim=True) > 0)
                ab_drop = ab * keep_mask.unsqueeze(1)
                ab = torch.where((ab_drop.sum(dim=2, keepdim=True) > 0) | (~any_avail), ab_drop, ab)
            yb = tr_y[idx_t].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(xb, ab)
                loss = masked_bce_with_options(logits, yb, pos_w, focal_gamma=focal_gamma, hard_neg_topk_frac=hard_neg_topk)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        # Validation selection
        model.calibration = None
        _, p_va = _predict_logits_and_probs(model, va_d, device)
        val_ap = float(np.mean([average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, h]), h], p_va[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]))
        if val_ap > best_ap:
            best_ap = val_ap
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 4:
                break

    if best_st:
        model.load_state_dict(best_st)
    _fit_platt_val(model, va_d, device)
    _, p_va_cal = _predict_logits_and_probs(model, va_d, device)
    thrs = _tune_val_thresholds(va_d["y"], p_va_cal)
    val_met = _eval_full(va_d["y"], p_va_cal, thrs)

    _, p_te_cal = _predict_logits_and_probs(model, te_d, device)
    test_met = _eval_full(te_d["y"], p_te_cal, thrs)
    per_scen = {
        f"s{sid}": _eval_full(sd["y"], _predict_logits_and_probs(model, sd, device)[1], thrs)
        for sid, sd in te_scen_map.items()
    }
    ho = _eval_handoff_fa(model, mod_dict, va_eps, te_eps, device)

    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO()
    torch.save({"best_model": best_st, "calibration": model.calibration, "val_thrs": thrs, "pos_weight": pw_vals}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    return {
        "name": name,
        "train_n": int(len(tr_use["y"])),
        "pos_weight_used": [round(float(x), 2) for x in pw_vals],
        "focal_gamma": focal_gamma,
        "balanced_sampler": use_balanced_sampler,
        "hard_neg_topk": hard_neg_topk,
        "train_stride": train_stride,
        "val_y1_pr_auc": val_met["y_1"]["pr_auc"],
        "val_mean_pr_auc": val_met["mean_pr_auc"],
        "val_metrics": val_met,
        "test_metrics": test_met,
        "per_scenario_test": per_scen,
        "handoff_test": ho,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr_v2 = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_v2 = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_v2 = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")
    te_v2_sc = {}
    for ep in te_v2:
        te_v2_sc.setdefault(int(ep["scenario_id"].iloc[0]), []).append(ep)

    tr_11 = pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl")
    va_11 = pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl")
    te_11 = pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl")
    # Build identical MM6-matched test set from all_11 test episodes (s21, s24 only) for pure 2-vs-6 diversity comparison!
    te_11_mm6 = [ep for ep in te_11 if int(ep["scenario_id"].iloc[0]) in (21, 24)]
    tr_11_2scen = [ep for ep in tr_11 if int(ep["scenario_id"].iloc[0]) in (17, 25)]
    te_11_sc = {}
    for ep in te_11:
        te_11_sc.setdefault(int(ep["scenario_id"].iloc[0]), []).append(ep)

    print("=== EXPERIMENT 1: DATA DIVERSITY (2 vs 6 Train Scenarios) & TEMPORAL OVERLAP CONTROL ===", flush=True)
    exp1_results = []

    # 1A: Sensor-only (LiDAR2D + Power + GPS) on 2 train scens [17,25] vs 6 train scens [17,18,19,25,26,29] -> Same Val [20,28], Test [21,24] & [21,24,27]
    for label, tr_eps, mods, fus, hd, stride in (
        ("div_2scen_lidar_pow_gps", tr_11_2scen, ["lidar_2d", "power", "gps"], "gated", "tcn", 1),
        ("div_6scen_lidar_pow_gps", tr_11, ["lidar_2d", "power", "gps"], "gated", "tcn", 1),
        ("div_2scen_power_only", tr_11_2scen, ["power"], "concat", "gru", 1),
        ("div_6scen_power_only", tr_11, ["power"], "concat", "gru", 1),
    ):
        md = {m: MOD_SENSOR_V1[m] for m in mods}
        tr_d = build_arrays(tr_eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        va_d = build_arrays(va_11, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_d_all = build_arrays(te_11, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_sc = {sid: build_arrays(eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for sid, eps in te_11_sc.items()}
        r = _train_one(label, md, tr_d, va_d, te_d_all, te_sc, va_11, te_11, fusion=fus, head=hd, epochs=12, train_stride=stride, seed=0, device=device)
        exp1_results.append(r)
        print(f"  [{label}] tr_n={r['train_n']} Val_y1={r['val_y1_pr_auc']:.4f} TestAll11_y1={r['test_metrics']['y_1']['pr_auc']:.4f} "
              f"(s21={r['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, s24={r['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}, s27={r['per_scenario_test']['s27']['y_1']['pr_auc']:.4f})", flush=True)

    # 1B: MM6 Temporal Overlap Stride (stride=1 vs stride=3 vs stride=5 on MM6 Gated-TCN)
    tr_mm6 = build_arrays(tr_v2, MOD_V2, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    va_mm6 = build_arrays(va_v2, MOD_V2, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    te_mm6 = build_arrays(te_v2, MOD_V2, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    te_mm6_sc = {sid: build_arrays(eps, MOD_V2, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for sid, eps in te_v2_sc.items()}
    for st in (1, 3, 5):
        r = _train_one(f"mm6_stride_{st}", MOD_V2, tr_mm6, va_mm6, te_mm6, te_mm6_sc, va_v2, te_v2, fusion="gated", head="tcn", epochs=14, train_stride=st, seed=0, device=device)
        exp1_results.append(r)
        print(f"  [mm6_stride_{st}] tr_n={r['train_n']} Val_y1={r['val_y1_pr_auc']:.4f} Test_y1={r['test_metrics']['y_1']['pr_auc']:.4f} ECE={r['test_metrics']['y_1']['ece']:.4f} FA/min={r['handoff_test']['fa_per_min']}", flush=True)

    print("\n=== EXPERIMENT 2: CLASS IMBALANCE SWEEP ON MM6 GATED-TCN (d=48) ===", flush=True)
    imbalance_configs = [
        ("imb_pw_10", "fixed10", 0.0, False, 0.0),
        ("imb_pw_20_base", "cap20", 0.0, False, 0.0),
        ("imb_pw_30", "cap30", 0.0, False, 0.0),
        ("imb_pw_35", "cap35", 0.0, False, 0.0),
        ("imb_pw_exact", "exact", 0.0, False, 0.0),
        ("imb_focal_0.5", "cap20", 0.5, False, 0.0),
        ("imb_focal_1.5", "cap20", 1.5, False, 0.0),
        ("imb_focal_2.0", "cap20", 2.0, False, 0.0),
        ("imb_bal_sampler_25", "unit", 0.0, True, 0.0),
        ("imb_hard_neg_30", "cap20", 0.0, False, 0.30),
    ]
    exp2_results = []
    for cname, pwm, fg, bsamp, hn in imbalance_configs:
        r = _train_one(
            cname, MOD_V2, tr_mm6, va_mm6, te_mm6, te_mm6_sc, va_v2, te_v2,
            fusion="gated", head="tcn", d_model=48, epochs=14,
            pw_mode=pwm, focal_gamma=fg, use_balanced_sampler=bsamp, hard_neg_topk=hn,
            seed=0, device=device,
        )
        exp2_results.append(r)
        m1 = r["test_metrics"]["y_1"]
        print(
            f"  [{cname:20s}] pw={r['pos_weight_used']} Val_y1={r['val_y1_pr_auc']:.4f} | "
            f"Test_y1: PR={m1['pr_auc']:.4f} ROC={m1['roc_auc']:.4f} P={m1['precision']:.4f} R={m1['recall']:.4f} F1={m1['f1']:.4f} "
            f"ECE={m1['ece']:.4f} FA/min={r['handoff_test']['fa_per_min']}",
            flush=True,
        )

    atomic_write_json({"exp1_diversity_overlap": exp1_results, "exp2_imbalance": exp2_results}, OUT_DIR / "exp1_2_summary.json")
    print(f"Saved {OUT_DIR / 'exp1_2_summary.json'}")


if __name__ == "__main__":
    main()
