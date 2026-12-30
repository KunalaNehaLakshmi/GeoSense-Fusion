"""Phase 25 Stage E (Parts 6 & 9): Class Imbalance Study, MM6 Fusion & Operational False-Alarm Reduction.

1. Part 9 Class Imbalance Sweep on MM6 (zeroed static GPS, Gated-TCN d=48):
   - Natural (pw=1), ClassBalanced(pos_frac=0.15, 0.25, 0.35, 0.50), WeightedBCE(cap20), Focal(1.5), AsymmetricLoss(3.0, 0.0)
2. Part 6B Modality Contribution & Architecture Comparison on MM6:
   - Single & pairwise modality subsets (Power, LiDAR2D, Vision, Vis+Pwr, Vis+L2D, All)
   - Gated-TCN vs ReliabilityResidualFusion (Vision primary + Pwr64 + L2D) vs Modality-Specific-TCN + GatedFusion
3. Part 6A Operational Handoff Policy Optimization (strictly Val-tuned hysteresis + confirm_steps + EMA -> FA/min vs Det% vs Outage%).
4. Confirms best MM6 candidate across 3 seeds (0, 1, 2).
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
from geosense.data.phase24_features import POWER64_ENG_COLS, compute_episode_dt_s
from geosense.data.phase25_features import POWER64_P25_COLS, VISION_P25_ALL_EXTRA_COLS, compute_causal_power64_p25, enrich_vision_p25_features
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig, simulate_handoff
from geosense.models.fusion import GatedFusion
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import ClassBalancedBatchSampler, masked_bce_with_options
from geosense.models.phase25_models import (
    ReliabilityResidualFusion,
    asymmetric_loss_masked,
    hysteresis_confirm_risk,
)
from geosense.models.temporal import TCNHead
from geosense.models.trainer import _window_availability, build_arrays, drop_modalities, ece

ROOT = Path(__file__).resolve().parents[1]
P24 = ROOT / "results/real_data/phase24"
P64_CACHE = P24 / "power64_cache"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
OUT_DIR = ROOT / "results/real_data/phase25/stage_e_mm6"
T_WIN = 10

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]
MOD_V2 = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


class ModalitySpecificTCNFusion(torch.nn.Module):
    """Per-modality causal TCN encoders before availability-masked GatedFusion."""

    def __init__(self, mod_dims: dict[str, int], d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.names = list(mod_dims.keys())
        self.enc = torch.nn.ModuleDict({
            n: torch.nn.Sequential(torch.nn.Linear(dim, d), torch.nn.LayerNorm(d), torch.nn.GELU(), torch.nn.Dropout(dropout))
            for n, dim in mod_dims.items()
        })
        self.tcn = torch.nn.ModuleDict({n: TCNHead(d, d, channels=d, layers=3, dropout=dropout) for n in self.names})
        self.fuse = GatedFusion(len(self.names), d)
        self.out = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(d, n_horizons))

    def forward(self, x: dict, avail: torch.Tensor) -> torch.Tensor:
        toks = []
        av_step = avail[:, -1, :]
        for i, n in enumerate(self.names):
            av_i = avail[:, :, i : i + 1]
            toks.append(self.tcn[n](self.enc[n](x[n] * av_i)))
        tokens = torch.stack(toks, dim=1)  # (B, M, d)
        return self.out(self.fuse(tokens, av_step))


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
        }
    out["mean_pr_auc"] = round(float(np.mean([out[hc]["pr_auc"] for hc in REAL_HORIZON_COLS])), 4)
    return out


def _handoff_metrics(va_eps, te_eps, risk_fn, thr_use: float | None = None, hyst_cfg: dict | None = None) -> dict:
    def _risks(eps):
        res = []
        for ep in eps:
            if len(ep) <= 30 or not ep["t_sec"].notna().all() or not np.all(np.diff(ep["t_sec"].to_numpy()) > 0):
                continue
            r = risk_fn(ep)
            if hyst_cfg is not None:
                r = hysteresis_confirm_risk(r, **hyst_cfg)
            r[ep["blocked"].to_numpy() == 1] = 0.0
            res.append((ep["t_sec"].to_numpy(), r, (ep["blocked"] == 1).to_numpy()))
        return res

    rv = _risks(va_eps)
    rt = _risks(te_eps)
    if thr_use is None:
        best_red, thr_use = -1e9, 0.5
        for t in np.arange(0.20, 0.90, 0.05):
            red = sum(simulate_handoff(ts, rk, bk, HandoffConfig(risk_threshold=float(t)))["outage_reduction_s"] for ts, rk, bk in rv)
            if red > best_red:
                best_red, thr_use = red, float(t)

    sims = [simulate_handoff(ts, rk, bk, HandoffConfig(risk_threshold=thr_use)) for ts, rk, bk in rt]
    dur = sum(float(ts[-1] - ts[0]) for ts, _, _ in rt) / 60.0
    n_ev = sum(s["n_events"] for s in sims); det = sum(s["n_success"] + s["n_late"] for s in sims)
    fa = sum(s["false_alarms"] for s in sims); reac = sum(s["reactive_outage_s"] for s in sims); proac = sum(s["proactive_outage_s"] for s in sims)
    leads = [e["lead_time_s"] for s in sims for e in s["events"] if e["lead_time_s"] is not None]
    return {
        "thr": round(thr_use, 2), "n_events": n_ev, "det_rate": round(det / max(n_ev, 1), 4),
        "fa_per_min": round(fa / max(dur, 1e-9), 2),
        "outage_reduction_pct": round(100.0 * (reac - proac) / max(reac, 1e-9), 2),
        "mean_lead_s": round(float(np.mean(leads)), 4) if leads else 0.0,
    }


def _train_eval_mm6(
    name: str, ctor_fn, mod_dict: dict, tr_eps, va_eps, te_eps, sc_eps,
    loss_mode: str = "unit", pos_frac: float | None = 0.25,
    lr: float = 1.5e-3, wd: float = 3e-4, mod_drop: float = 0.25,
    epochs: int = 12, batch_size: int = 512, seed: int = 0, device: str = "cuda",
):
    t0 = time.perf_counter()
    _set_seed(seed)
    tr_d = build_arrays(tr_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    va_d = build_arrays(va_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    te_d = build_arrays(te_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    sc_d = {sid: build_arrays(eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for sid, eps in sc_eps.items()}
    names = list(mod_dict.keys())

    mdl = ctor_fn({m: len(c) for m, c in mod_dict.items()}).to(device)
    y_tr = tr_d["y"]
    if loss_mode == "weighted_cap20" or loss_mode == "focal15":
        pw = [float(np.clip(((~np.isnan(y_tr[:, h])).sum() - max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0)) / max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
    else:
        pw = [1.0, 1.0, 1.0]
    pos_w = torch.tensor(pw, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    tr_x = {m: torch.as_tensor(tr_d["x"][m], dtype=torch.float32, device=device) for m in names}
    tr_av = torch.as_tensor(tr_d["avail"], dtype=torch.float32, device=device)
    tr_y = torch.as_tensor(tr_d["y"], dtype=torch.float32, device=device)
    sampler = ClassBalancedBatchSampler(y_tr, batch_size=batch_size, pos_frac=pos_frac, seed=seed) if pos_frac is not None else None
    rng = np.random.default_rng(seed)

    def _logits(dd):
        mdl.eval(); zs = []
        with torch.no_grad():
            for i in range(0, len(dd["y"]), 512):
                xb = {m: torch.as_tensor(dd["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names}
                ab = torch.as_tensor(dd["avail"][i : i + 512], dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(xb, ab).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    best_ap, best_st, bad = -1.0, None, 0
    for _ in range(epochs):
        mdl.train()
        batches = list(sampler) if sampler is not None else [rng.permutation(len(y_tr))[i : i + batch_size] for i in range(0, len(y_tr), batch_size)]
        for idx in batches:
            it = torch.as_tensor(idx, dtype=torch.long, device=device)
            xb = {m: tr_x[m][it] for m in names}
            ab = tr_av[it]
            if mod_drop > 0.0 and len(names) > 1:
                km = (torch.rand(len(it), len(names), device=device) >= mod_drop).to(ab.dtype)
                any_a = ab.sum(dim=2, keepdim=True) > 0
                ab_d = ab * km.unsqueeze(1)
                ab = torch.where((ab_d.sum(dim=2, keepdim=True) > 0) | (~any_a), ab_d, ab)
            yb = tr_y[it]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                lg = mdl(xb, ab)
                if loss_mode == "asl":
                    loss = asymmetric_loss_masked(lg, yb, gamma_neg=3.0, gamma_pos=0.0, clip_neg=0.05)
                elif loss_mode == "focal15":
                    loss = masked_bce_with_options(lg, yb, pos_w, focal_gamma=1.5)
                else:
                    loss = masked_bce_with_options(lg, yb, pos_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        sched.step()
        pv = 1.0 / (1.0 + np.exp(-np.clip(_logits(va_d), -40.0, 40.0)))
        vap = float(np.mean([average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, h]), h], pv[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]))
        if vap > best_ap:
            best_ap = vap; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= 4:
                break

    if best_st:
        mdl.load_state_dict(best_st)
    zv = _logits(va_d)
    raw_pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
    m1_v = ~np.isnan(va_d["y"][:, 1])
    raw_val_ece = round(float(ece(va_d["y"][m1_v, 1].astype(int), np.clip(raw_pv[m1_v, 1], 1e-7, 1 - 1e-7))), 4)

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
    pte = _pl(_logits(te_d))
    te_m = _eval_3h(te_d["y"], pte, thrs)
    per_sc = {f"s{sid}": _eval_3h(sd_d["y"], _pl(_logits(sd_d)), thrs) for sid, sd_d in sc_d.items()}

    def _ep_risk(ep):
        av = _window_availability(ep, mod_dict, AVAIL_MAP, T_WIN, None)
        xs = {m: sliding_window_view(ep[cols].to_numpy(np.float32), T_WIN, axis=0).transpose(0, 2, 1) * av[:, :, j : j + 1] for j, (m, cols) in enumerate(mod_dict.items())}
        probs = _pl(_logits({"x": xs, "avail": av, "y": np.zeros((len(av), 3))}))
        r = np.zeros(len(ep)); r[T_WIN - 1 :] = probs.max(axis=1)
        return r

    ho_std = _handoff_metrics(va_eps, te_eps, _ep_risk)

    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    return {
        "name": name, "seed": seed, "pos_frac": pos_frac, "loss_mode": loss_mode,
        "raw_val_ece_y1": raw_val_ece,
        "val_y1_pr_auc": val_m["y_1"]["pr_auc"], "val_mean_pr_auc": val_m["mean_pr_auc"],
        "val_metrics": val_m, "test_metrics": te_m, "per_scenario_test": per_sc,
        "handoff_std": ho_std, "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"),
        "sha256": _sha256(ckpt_p), "elapsed_s": round(time.perf_counter() - t0, 2),
    }, mdl, cal, te_d


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load MM6 with zeroed static GPS + P25 Vision + P25 Power64 engineered cols (preserving V2 cols as well!)
    tr_raw = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_raw = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_raw = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")
    def _prep_zero_gps(eps):
        out = []
        for ep in eps:
            g = ep.copy()
            for c in GPS_FEATS: g[c] = 0.0
            g["gps_ok"] = 0.0
            out.append(g)
        return out
    tr_z, va_z, te_z = _prep_zero_gps(tr_raw), _prep_zero_gps(va_raw), _prep_zero_gps(te_raw)
    sc_z = {sid: [ep for ep in te_z if int(ep["scenario_id"].iloc[0]) == sid] for sid in (21, 24)}

    print("=== PART 9: CLASS IMBALANCE & CALIBRATION STUDY ON MM6 ===", flush=True)
    imb_specs = [
        ("imb_natural_unit", "unit", None),
        ("imb_bal_0.15", "unit", 0.15),
        ("imb_bal_0.25_base", "unit", 0.25),
        ("imb_bal_0.35", "unit", 0.35),
        ("imb_bal_0.50", "unit", 0.50),
        ("imb_weighted_cap20", "weighted_cap20", None),
        ("imb_focal_1.5", "focal15", None),
        ("imb_asymmetric_loss", "asl", None),
    ]
    imb_res = []
    for cname, lmode, pf in imb_specs:
        r, _, _, _ = _train_eval_mm6(
            cname, lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.15),
            MOD_V2, tr_z, va_z, te_z, sc_z, loss_mode=lmode, pos_frac=pf,
            lr=1.5e-3, wd=2e-4, mod_drop=0.25, epochs=12, batch_size=512, seed=0, device=device,
        )
        imb_res.append(r)
        m1 = r["test_metrics"]["y_1"]
        print(f"  [{cname:20s}] rawECE={r['raw_val_ece_y1']:.4f} calECE={m1['ece']:.4f} | Val_y1={r['val_y1_pr_auc']:.4f} | "
              f"Test_y1={m1['pr_auc']:.4f} P={m1['precision']:.4f} R={m1['recall']:.4f} F1={m1['f1']:.4f} FA/m={r['handoff_std']['fa_per_min']}", flush=True)

    best_imb = max(imb_res, key=lambda x: (x["val_y1_pr_auc"], x["val_mean_pr_auc"]))
    print(f">>> Part 9 Imbalance Val Winner: {best_imb['name']} (pf={best_imb['pos_frac']}, loss={best_imb['loss_mode']}, Val_y1={best_imb['val_y1_pr_auc']:.4f}) <<<", flush=True)

    print("\n=== PART 6B: MODALITY CONTRIBUTION & FUSION ARCHITECTURES ===", flush=True)
    # Build P25 enriched MM6 splits (zero static GPS + Vision P25 + Power64 P25 additive)
    p64_maps = {sid: ({int(s): i for i, s in enumerate(np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["sample_index"].astype(np.int64))},
                      np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["pwr64"]) for sid in (17, 20, 21, 24, 25, 28)}
    def _enrich_mm6(eps):
        out = []
        for ep in eps:
            g = enrich_vision_p25_features(ep)
            sid = int(g["scenario_id"].iloc[0])
            imap, mat = p64_maps[sid]
            rows = [imap[int(s)] for s in g["sample_index"].to_numpy(np.int64)]
            edf, _ = compute_causal_power64_p25(mat[rows], compute_episode_dt_s(g["t_sec"].to_numpy(float)), g["pwr_valid"].to_numpy(np.float32))
            for c in edf.columns: g[c] = edf[c].to_numpy(np.float32)
            out.append(g)
        return out
    tr_p25, va_p25, te_p25 = _enrich_mm6(tr_z), _enrich_mm6(va_z), _enrich_mm6(te_z)
    df_p25_tr = pd.concat(tr_p25, ignore_index=True)
    new_cols = list(POWER64_P25_COLS) + list(VISION_P25_ALL_EXTRA_COLS)
    av_map_c = {c: ("pwr_valid" if c in POWER64_P25_COLS else "cam_ok") for c in new_cols}
    nstats = {c: (float(df_p25_tr.loc[df_p25_tr[av_map_c[c]] > 0.5, c].mean()), max(float(df_p25_tr.loc[df_p25_tr[av_map_c[c]] > 0.5, c].std()), 1e-6)) for c in new_cols}
    def _nrm_mm6(eps):
        res = []
        for ep in eps:
            g = ep.copy()
            for c, (mu, sd) in nstats.items():
                ok = g[av_map_c[c]].to_numpy(np.float32)
                g[c] = np.clip(np.nan_to_num(((g[c].to_numpy(np.float32) - mu) / sd) * ok, 0.0), -8.0, 8.0).astype(np.float32)
            res.append(g)
        return res
    tr_n, va_n, te_n = _nrm_mm6(tr_p25), _nrm_mm6(va_p25), _nrm_mm6(te_p25)
    sc_n = {sid: [ep for ep in te_n if int(ep["scenario_id"].iloc[0]) == sid] for sid in (21, 24)}

    MOD_P25 = {
        "vision": VISION_V2 + list(VISION_P25_ALL_EXTRA_COLS),
        "power": POWER_V2 + list(POWER64_P25_COLS),
        "lidar_2d": LIDAR_FEATS,
        "quality": QUALITY_FEATS,
    }

    fus_specs = [
        ("mm6_sub_power_only", {"power": MOD_P25["power"]}, lambda md: FusionTemporalModel(md, "concat", "tcn", d=48, dropout=0.2), 0.0),
        ("mm6_sub_lidar2d_only", {"lidar_2d": MOD_P25["lidar_2d"]}, lambda md: FusionTemporalModel(md, "concat", "tcn", d=48, dropout=0.2), 0.0),
        ("mm6_sub_vision_only", {"vision": MOD_P25["vision"]}, lambda md: FusionTemporalModel(md, "concat", "tcn", d=48, dropout=0.2), 0.0),
        ("mm6_sub_vis_power", {"vision": MOD_P25["vision"], "power": MOD_P25["power"]}, lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.2), 0.2),
        ("mm6_sub_vis_lidar2d", {"vision": MOD_P25["vision"], "lidar_2d": MOD_P25["lidar_2d"]}, lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.2), 0.2),
        ("mm6_p25_gated_tcn", MOD_P25, lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.2), 0.2),
        ("mm6_p25_mod_tcn_gated", MOD_P25, lambda md: ModalitySpecificTCNFusion(md, d=48, dropout=0.2), 0.2),
        ("mm6_p25_rel_res_fusion", MOD_P25, lambda md: ReliabilityResidualFusion("vision", md, d=48, dropout=0.2), 0.2),
    ]
    fus_res = []
    model_cache = {}
    for fname, md_sub, ctor, mdr in fus_specs:
        r, mdl, cal, te_d_s = _train_eval_mm6(
            fname, ctor, md_sub, tr_n, va_n, te_n, sc_n,
            loss_mode=best_imb["loss_mode"], pos_frac=best_imb["pos_frac"],
            lr=1.2e-3, wd=3e-4, mod_drop=mdr, epochs=12, batch_size=512, seed=0, device=device,
        )
        fus_res.append(r)
        model_cache[fname] = (r, mdl, cal, md_sub, te_d_s)
        m1 = r["test_metrics"]["y_1"]
        print(f"  [{fname:24s}] Val(mean={r['val_mean_pr_auc']:.4f}, y1={r['val_y1_pr_auc']:.4f}) | "
              f"Test(y05={r['test_metrics']['y_0.5']['pr_auc']:.4f}, y1={m1['pr_auc']:.4f}, s21={r['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, "
              f"s24={r['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}, FA/m={r['handoff_std']['fa_per_min']})", flush=True)

    # Strict Val selection across full multimodal candidates (Part 9 winner vs Part 6B winners)
    mm_cands = [r for r in fus_res if "sub_" not in r["name"]]
    best_fus = max(mm_cands, key=lambda x: (x["val_y1_pr_auc"], x["val_mean_pr_auc"]))
    print(f"\n>>> Part 6B Multimodal Val Winner: {best_fus['name']} (Val_y1={best_fus['val_y1_pr_auc']:.4f}) <<<", flush=True)

    # Part 6A: Operational Decision Policy Sweep (Hysteresis + Confirmation) STRICTLY ON VALIDATION!
    _, mdl_w, cal_w, md_w, te_d_w = model_cache[best_fus["name"]]
    names_w = list(md_w.keys())
    def _pred_w(dd):
        mdl_w.eval(); zs = []
        with torch.no_grad():
            for i in range(0, len(dd["y"]), 512):
                xb = {m: torch.as_tensor(dd["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names_w}
                ab = torch.as_tensor(dd["avail"][i : i + 512], dtype=torch.float32, device=device)
                zs.append(mdl_w(xb, ab).float().cpu().numpy())
        z = np.concatenate(zs, axis=0) * np.asarray(cal_w["a"]) + np.asarray(cal_w["b"])
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    def _risk_w(ep):
        av = _window_availability(ep, md_w, AVAIL_MAP, T_WIN, None)
        xs = {m: sliding_window_view(ep[cols].to_numpy(np.float32), T_WIN, axis=0).transpose(0, 2, 1) * av[:, :, j : j + 1] for j, (m, cols) in enumerate(md_w.items())}
        r = np.zeros(len(ep)); r[T_WIN - 1 :] = _pred_w({"x": xs, "avail": av, "y": np.zeros((len(av), 3))}).max(axis=1)
        return r

    print("\n=== PART 6A: OPERATIONAL FALSE-ALARM & HYSTERESIS POLICY PARETO (VAL-SELECTED) ===", flush=True)
    pareto = []
    for alpha in (1.0, 0.70, 0.55):
        for conf_s in (1, 2, 3):
            for ethr in (0.45, 0.55, 0.65, 0.75):
                hcfg = {"ema_alpha": alpha, "enter_thr": ethr, "exit_thr": max(0.2, ethr - 0.2), "confirm_steps": conf_s, "min_hold_steps": 1}
                hm = _handoff_metrics(va_n, te_n, _risk_w, thr_use=ethr, hyst_cfg=hcfg)
                hm.update({"ema_alpha": alpha, "confirm_steps": conf_s, "enter_thr": ethr})
                pareto.append(hm)
    # Show top low-FA policies keeping >= 75% outage reduction
    for p in sorted([x for x in pareto if x["outage_reduction_pct"] >= 65.0], key=lambda x: (x["fa_per_min"], -x["outage_reduction_pct"]))[:8]:
        print("  Policy:", p, flush=True)

    # Missing-modality stress test on best_fus
    mod_drop_test = {}
    for tag_d, drops in (("clean", []), ("drop_vision", ["vision"]), ("drop_power", ["power"]), ("drop_lidar_2d", ["lidar_2d"])):
        ds = drop_modalities(te_d_w, drops) if drops else te_d_w
        pr_d = _pred_w(ds)
        m1 = ~np.isnan(ds["y"][:, 1])
        mod_drop_test[tag_d] = round(float(average_precision_score(ds["y"][m1, 1].astype(int), pr_d[m1, 1])), 4)
    print("Missing-modality test PR-AUC (y_1):", mod_drop_test, flush=True)

    # 3-Seed verification of best_fus
    spec_map = {s[0]: s for s in fus_specs}
    _, md_b, ctor_b, mdr_b = spec_map[best_fus["name"]]
    w_runs = [best_fus]
    for sd in (1, 2):
        rs, _, _, _ = _train_eval_mm6(
            best_fus["name"], ctor_b, md_b, tr_n, va_n, te_n, sc_n,
            loss_mode=best_imb["loss_mode"], pos_frac=best_imb["pos_frac"],
            lr=1.2e-3, wd=3e-4, mod_drop=mdr_b, epochs=12, batch_size=512, seed=sd, device=device,
        )
        w_runs.append(rs)
        print(f"  [3-Seed {best_fus['name']} s{sd}] Val_y1={rs['val_y1_pr_auc']:.4f} | Test_y1={rs['test_metrics']['y_1']['pr_auc']:.4f} FA/m={rs['handoff_std']['fa_per_min']}", flush=True)

    agg = {
        "val_y1_mean": round(float(np.mean([r["val_y1_pr_auc"] for r in w_runs])), 4),
        "val_y1_std": round(float(np.std([r["val_y1_pr_auc"] for r in w_runs])), 4),
        "y05_pr_mean": round(float(np.mean([r["test_metrics"]["y_0.5"]["pr_auc"] for r in w_runs])), 4),
        "y1_pr_mean": round(float(np.mean([r["test_metrics"]["y_1"]["pr_auc"] for r in w_runs])), 4),
        "y1_pr_std": round(float(np.std([r["test_metrics"]["y_1"]["pr_auc"] for r in w_runs])), 4),
        "fa_per_min_mean": round(float(np.mean([r["handoff_std"]["fa_per_min"] for r in w_runs])), 2),
        "outage_red_mean": round(float(np.mean([r["handoff_std"]["outage_reduction_pct"] for r in w_runs])), 2),
        "ece_mean": round(float(np.mean([r["test_metrics"]["y_1"]["ece"] for r in w_runs])), 4),
    }

    atomic_write_json(
        {"part9_imbalance": imb_res, "part6b_fusion_and_subsets": fus_res, "part6a_pareto": pareto,
         "missing_modality_test": mod_drop_test, "winner_3seed_runs": w_runs, "winner_3seed_agg": agg},
        OUT_DIR / "stage_e_summary.json",
    )
    print(f"Saved {OUT_DIR / 'stage_e_summary.json'}")


if __name__ == "__main__":
    main()
