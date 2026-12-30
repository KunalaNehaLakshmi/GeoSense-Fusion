"""Phase 24 Controlled Experiments 6 & 7:
- Exp 6 (MM6): Multimodal integration of validated causal features (Power64, Vision dt-continuity,
  static GPS removal), ClassBalancedBatchSampler(0.25), regularization (wd=5e-4, dropout=0.25),
  and fusion/temporal architectures (Gated/MoE/CrossAttn + TCN/tf_enc + End-to-End Spatial Power64 CNN).
- Exp 7A (ALL11): Multimodal Sensor Fusion upgrade (LiDAR2D + Power64 + No Static GPS + Bal25).

Strict Validation-only selection ([20, 28]); saves incremental results and .pt checkpoints under results/real_data/phase24/exp6_7/.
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
from geosense.models.fusion import FUSIONS
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import (
    ClassBalancedBatchSampler,
    Power64BeamCNNEncoder,
    masked_bce_with_options,
)
from geosense.models.temporal import HEADS
from geosense.models.trainer import _window_availability, build_arrays, ece

ROOT = Path(__file__).resolve().parents[1]
P64_CACHE = ROOT / "results/real_data/phase24/power64_cache"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
OUT_DIR = ROOT / "results/real_data/phase24/exp6_7"
T_WIN = 10

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]

MOD_V2 = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
VISION_P24 = VISION_V2 + list(VISION_P24_EXTRA_COLS)
POWER_P24 = list(POWER64_ENG_COLS) + ["pow_d3", "pow_std20", "pow_drop_rate"]
MOD_P24 = {"vision": VISION_P24, "power": POWER_P24, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


class MultimodalP24WithSpatialPower64(torch.nn.Module):
    """Fuses Spatial 64-beam Power CNN + tabular modalities with availability-masked Fusion + Temporal Head."""

    def __init__(self, tab_dims: dict[str, int], fusion: str = "gated", head: str = "tcn", d: int = 48, n_horizons: int = 3, dropout: float = 0.2):
        super().__init__()
        self.tab_names = [n for n in tab_dims if n != "power64"]
        self.all_names = list(tab_dims.keys())
        self.power_cnn = Power64BeamCNNEncoder(in_channels=3, out=d, dropout=dropout)
        self.proj = torch.nn.ModuleDict({
            n: torch.nn.Sequential(torch.nn.Linear(tab_dims[n], d), torch.nn.GELU(), torch.nn.LayerNorm(d), torch.nn.Dropout(dropout))
            for n in self.tab_names
        })
        self.fusion = FUSIONS[fusion](len(self.all_names), d)
        self.head = HEADS[head](d, n_horizons, dropout=dropout)

    def forward(self, x: dict, avail: torch.Tensor) -> torch.Tensor:
        B, T, M = avail.shape
        toks = []
        for i, n in enumerate(self.all_names):
            av_i = avail[..., i : i + 1]
            if n == "power64":
                xp = x[n] * av_i.unsqueeze(-1)  # (B, T, 3, 64)
                z = self.power_cnn(xp.reshape(B * T, *xp.shape[2:])).reshape(B, T, -1)
            else:
                z = self.proj[n](x[n] * av_i)
            toks.append(z)
        tokens = torch.stack(toks, dim=2)  # (B, T, M, d)
        fused = self.fusion(tokens.reshape(B * T, M, -1), avail.reshape(B * T, M)).reshape(B, T, -1)
        return self.head(fused)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _load_p64_maps(sids: tuple[int, ...]) -> dict:
    out = {}
    for sid in sids:
        z = np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")
        out[sid] = ({int(s): i for i, s in enumerate(z["sample_index"].astype(np.int64))}, z["pwr64"])
    return out


def _enrich_split_causal(tr_eps, va_eps, te_eps, p64_maps, add_vision: bool = True, zero_gps: bool = True):
    def _enrich_raw(eps):
        out, seqs = [], []
        for ep in eps:
            g = enrich_vision_temporal_continuity(ep) if add_vision else ep.copy().reset_index(drop=True)
            sid = int(g["scenario_id"].iloc[0])
            idx_map, mat = p64_maps[sid]
            rows = [idx_map[int(s)] for s in g["sample_index"].to_numpy(np.int64)]
            dt = compute_episode_dt_s(g["t_sec"].to_numpy(np.float64))
            pv = g["pwr_valid"].to_numpy(np.float32)
            eng_df, seq64 = compute_causal_power64(mat[rows], dt, pv)
            for c in eng_df.columns:
                g[c] = eng_df[c].to_numpy(np.float32)
            if zero_gps:
                for c in GPS_FEATS:
                    g[c] = 0.0
                g["gps_ok"] = 0.0
            out.append(g)
            seqs.append((seq64 * pv[:, None, None]).astype(np.float32))
        return out, seqs

    tr_r, tr_seq = _enrich_raw(tr_eps)
    va_r, va_seq = _enrich_raw(va_eps)
    te_r, te_seq = _enrich_raw(te_eps)

    df_tr = pd.concat(tr_r, ignore_index=True)
    norm_cols = list(POWER64_ENG_COLS) + (list(VISION_P24_EXTRA_COLS) if add_vision else [])
    avail_col_for = {c: ("pwr_valid" if c in POWER64_ENG_COLS else "cam_ok") for c in norm_cols}
    stats = {}
    for c in norm_cols:
        m = (df_tr[avail_col_for[c]] > 0.5).to_numpy()
        v = df_tr.loc[m, c].to_numpy(np.float64)
        v = v[np.isfinite(v)]
        mu = float(v.mean()) if len(v) else 0.0
        sd = float(v.std()) if len(v) else 1.0
        stats[c] = (mu, sd if sd > 1e-6 else 1.0)

    def _apply(eps):
        res = []
        for ep in eps:
            g = ep.copy()
            for c, (mu, sd) in stats.items():
                ok = g[avail_col_for[c]].to_numpy(np.float32)
                g[c] = np.clip(np.nan_to_num(((g[c].to_numpy(np.float32) - mu) / sd) * ok, 0.0), -8.0, 8.0).astype(np.float32)
            res.append(g)
        return res

    return _apply(tr_r), tr_seq, _apply(va_r), va_seq, _apply(te_r), te_seq


def _attach_seq64_windows(episodes: list[pd.DataFrame], seqs: list[np.ndarray], mod_dict: dict) -> dict:
    av_map_full = {**AVAIL_MAP, "power64": "pwr_valid"}
    xs = {k: [] for k in mod_dict}
    ys, av_l = [], []
    for ep, seq in zip(episodes, seqs):
        if len(ep) < T_WIN:
            continue
        blk = ep["blocked"].to_numpy()[T_WIN - 1 :]
        y = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)[T_WIN - 1 :]
        keep = (blk == 0) & ~np.isnan(y).all(axis=1)
        if not keep.any():
            continue
        av = _window_availability(ep, mod_dict, av_map_full, T_WIN, None)[keep].astype(np.float32)
        av_l.append(av)
        ys.append(y[keep].astype(np.float32))
        for j, (m, cols) in enumerate(mod_dict.items()):
            if m == "power64":
                w = np.transpose(sliding_window_view(seq, T_WIN, axis=0), (0, 3, 1, 2))[keep].astype(np.float32)
                xs[m].append(w * av[:, :, j : j + 1, None])
            else:
                w = sliding_window_view(ep[cols].to_numpy(np.float32), T_WIN, axis=0).transpose(0, 2, 1)[keep].astype(np.float32)
                xs[m].append(w * av[:, :, j : j + 1])

    out = {
        "x": {m: np.concatenate(v, axis=0) for m, v in xs.items()},
        "y": np.concatenate(ys, axis=0),
        "avail": np.concatenate(av_l, axis=0),
        "names": list(mod_dict.keys()),
    }
    n_tot = len(out["y"])
    assert len(out["avail"]) == n_tot and all(len(v) == n_tot for v in out["x"].values()), "Window alignment mismatch!"
    return out


def _fit_platt_eval(model, names: list[str], va_d: dict, te_d: dict, te_eps: list[pd.DataFrame], te_seqs: list[np.ndarray], mod_dict: dict, has_p64: bool, device: str):
    def _pred_logits(d: dict) -> np.ndarray:
        model.eval()
        zs = []
        n = len(d["y"])
        with torch.no_grad():
            for i in range(0, n, 512):
                xb = {m: torch.as_tensor(d["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names}
                ab = torch.as_tensor(d["avail"][i : i + 512], dtype=torch.float32, device=device)
                zs.append(model(xb, ab).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    zv = _pred_logits(va_d)
    a, b = [], []
    for h in range(3):
        mv = ~np.isnan(va_d["y"][:, h])
        lr = LogisticRegression(C=1e4).fit(zv[mv, h : h + 1], va_d["y"][mv, h].astype(int))
        a.append(float(lr.coef_[0, 0])); b.append(float(lr.intercept_[0]))
    cal = {"a": a, "b": b}

    def _prob(z):
        zs = z * np.asarray(cal["a"]) + np.asarray(cal["b"])
        return 1.0 / (1.0 + np.exp(-np.clip(zs, -40.0, 40.0)))

    pv = _prob(zv)
    thrs = []
    for h in range(3):
        mv = ~np.isnan(va_d["y"][:, h]); yyv, ppv = va_d["y"][mv, h].astype(int), pv[mv, h]
        bf, bt = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > bf:
                bf, bt = float(f1), float(t)
        thrs.append(bt)

    def _met(yt, pr_arr):
        out = {}
        for h, hc in enumerate(REAL_HORIZON_COLS):
            m = ~np.isnan(yt[:, h]); yy = yt[m, h].astype(int)
            pp = np.clip(pr_arr[m, h].astype(float), 1e-7, 1.0 - 1e-7)
            pred = (pp >= thrs[h]).astype(int)
            pr, rc, f1, _ = precision_recall_fscore_support(yy, pred, average="binary", zero_division=0)
            tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
            out[hc] = {
                "n": int(m.sum()), "pos": int(yy.sum()), "threshold": thrs[h],
                "pr_auc": round(float(average_precision_score(yy, pp)), 4),
                "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
                "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
                "ece": round(float(ece(yy, pp)), 4), "brier": round(float(brier_score_loss(yy, pp)), 4),
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            }
        out["mean_pr_auc"] = round(float(np.mean([out[hc]["pr_auc"] for hc in REAL_HORIZON_COLS])), 4)
        out["mean_roc_auc"] = round(float(np.mean([out[hc]["roc_auc"] for hc in REAL_HORIZON_COLS])), 4)
        return out

    val_met = _met(va_d["y"], pv)
    zte = _pred_logits(te_d)
    pte = _prob(zte)
    te_met = _met(te_d["y"], pte)

    # Per-scenario test
    te_sc = {}
    te_map = {}
    for ep, seq in zip(te_eps, te_seqs):
        te_map.setdefault(int(ep["scenario_id"].iloc[0]), []).append((ep, seq))
    for sid, pairs in te_map.items():
        eps_s, seqs_s = [p[0] for p in pairs], [p[1] for p in pairs]
        sd = _attach_seq64_windows(eps_s, seqs_s, mod_dict) if has_p64 else build_arrays(eps_s, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_sc[f"s{sid}"] = _met(sd["y"], _prob(_pred_logits(sd)))

    # Fast handoff FA/min using Val threshold on Test episodes
    te_valid = [(ep, seq) for ep, seq in zip(te_eps, te_seqs) if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]
    av_map_full = {**AVAIL_MAP, "power64": "pwr_valid"}
    sims, dur_min = [], 0.0
    for ep, seq in te_valid:
        av = _window_availability(ep, mod_dict, av_map_full, T_WIN, None)
        xs = {}
        for j, (m, cols) in enumerate(mod_dict.items()):
            if m == "power64":
                xs[m] = np.transpose(sliding_window_view(seq, T_WIN, axis=0), (0, 3, 1, 2)) * av[:, :, j : j + 1, None]
            else:
                xs[m] = sliding_window_view(ep[cols].to_numpy(np.float32), T_WIN, axis=0).transpose(0, 2, 1) * av[:, :, j : j + 1]
        probs = _prob(_pred_logits({"x": xs, "avail": av, "y": np.zeros((len(av), 3))}))
        risk = np.zeros(len(ep))
        risk[T_WIN - 1 :] = probs.max(axis=1)
        risk[ep["blocked"].to_numpy() == 1] = 0.0
        sims.append(simulate_handoff(ep["t_sec"].to_numpy(), risk, (ep["blocked"] == 1).to_numpy(), HandoffConfig(risk_threshold=thrs[1])))
        dur_min += float(ep["t_sec"].iloc[-1] - ep["t_sec"].iloc[0]) / 60.0
    n_ev = sum(s["n_events"] for s in sims); det = sum(s["n_success"] + s["n_late"] for s in sims); fa = sum(s["false_alarms"] for s in sims)
    reac = sum(s["reactive_outage_s"] for s in sims); proac = sum(s["proactive_outage_s"] for s in sims)
    ho = {
        "thr": thrs[1], "det_rate": round(det / max(n_ev, 1), 4),
        "fa_per_min": round(fa / max(dur_min, 1e-9), 2),
        "outage_reduction_pct": round(100.0 * (reac - proac) / max(reac, 1e-9), 2),
    }
    return cal, thrs, val_met, te_met, te_sc, ho, pte


def _train_mm_model(
    name: str,
    model_ctor,
    mod_dict: dict,
    tr_eps, tr_seqs,
    va_eps, va_seqs,
    te_eps, te_seqs,
    has_p64: bool = False,
    lr: float = 1.5e-3,
    wd: float = 1e-4,
    mod_dropout: float = 0.25,
    bal_sampler: bool = False,
    focal_gamma: float = 0.0,
    batch_size: int = 512,
    epochs: int = 12,
    seed: int = 0,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    tr_d = _attach_seq64_windows(tr_eps, tr_seqs, mod_dict) if has_p64 else build_arrays(tr_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    va_d = _attach_seq64_windows(va_eps, va_seqs, mod_dict) if has_p64 else build_arrays(va_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    te_d = _attach_seq64_windows(te_eps, te_seqs, mod_dict) if has_p64 else build_arrays(te_eps, mod_dict, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)

    names = list(mod_dict.keys())
    model = model_ctor().to(device)
    y_tr = tr_d["y"]
    if bal_sampler:
        pos_w = torch.ones(3, dtype=torch.float32, device=device)
    else:
        pw = []
        for h in range(3):
            m = ~np.isnan(y_tr[:, h]); pos = max(float(y_tr[m, h].sum()), 1.0)
            pw.append(float(np.clip((m.sum() - pos) / pos, 1.0, 20.0)))
        pos_w = torch.tensor(pw, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    tr_x = {m: torch.as_tensor(tr_d["x"][m], dtype=torch.float32) for m in names}
    tr_av = torch.as_tensor(tr_d["avail"], dtype=torch.float32)
    tr_y = torch.as_tensor(tr_d["y"], dtype=torch.float32)
    sampler = ClassBalancedBatchSampler(tr_d["y"], batch_size=batch_size, pos_frac=0.25, seed=seed) if bal_sampler else None
    rng = np.random.default_rng(seed)

    best_ap, best_st, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        batches = list(sampler) if sampler is not None else [rng.permutation(len(tr_y))[i : i + batch_size] for i in range(0, len(tr_y), batch_size)]
        for idx in batches:
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            xb = {m: tr_x[m][idx_t].to(device) for m in names}
            ab = tr_av[idx_t].to(device)
            if mod_dropout > 0.0 and len(names) > 1:
                keep_m = (torch.rand(len(idx_t), len(names), device=device) >= mod_dropout).to(ab.dtype)
                any_a = (ab.sum(dim=2, keepdim=True) > 0)
                ab_d = ab * keep_m.unsqueeze(1)
                ab = torch.where((ab_d.sum(dim=2, keepdim=True) > 0) | (~any_a), ab_d, ab)
            yb = tr_y[idx_t].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = masked_bce_with_options(model(xb, ab), yb, pos_w, focal_gamma=focal_gamma)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        sched.step()

        model.eval()
        zs = []
        with torch.no_grad():
            for i in range(0, len(va_d["y"]), 512):
                xb = {m: torch.as_tensor(va_d["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names}
                ab = torch.as_tensor(va_d["avail"][i : i + 512], dtype=torch.float32, device=device)
                zs.append(model(xb, ab).float().cpu().numpy())
        pv = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate(zs, axis=0), -40.0, 40.0)))
        val_ap = float(np.mean([average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, h]), h], pv[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]))
        if val_ap > best_ap:
            best_ap = val_ap
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 3:
                break

    if best_st:
        model.load_state_dict(best_st)
    cal, thrs, val_m, te_m, te_sc, ho, pte = _fit_platt_eval(model, names, va_d, te_d, te_eps, te_seqs, mod_dict, has_p64, device)

    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO()
    torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs, "seed": seed}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    # Exact reload check
    mdl_re = model_ctor().to(device)
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    mdl_re.load_state_dict(ck["best_model"]); mdl_re.eval()
    zs_re = []
    with torch.no_grad():
        for i in range(0, len(te_d["y"]), 512):
            xb = {m: torch.as_tensor(te_d["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names}
            ab = torch.as_tensor(te_d["avail"][i : i + 512], dtype=torch.float32, device=device)
            zs_re.append(mdl_re(xb, ab).float().cpu().numpy())
    zs_re_arr = np.concatenate(zs_re, axis=0) * np.asarray(ck["calibration"]["a"]) + np.asarray(ck["calibration"]["b"])
    pte_re = 1.0 / (1.0 + np.exp(-np.clip(zs_re_arr, -40.0, 40.0)))
    repro_diff = float(np.max(np.abs(pte_re - pte)))

    pred_p = OUT_DIR / f"{name}_s{seed}_test_preds.npz"
    buf_npz = io.BytesIO()
    np.savez_compressed(buf_npz, y_true=te_d["y"], probs=pte)
    atomic_write_bytes(buf_npz.getvalue(), pred_p)

    return {
        "name": name, "seed": seed, "val_y1_pr_auc": val_m["y_1"]["pr_auc"],
        "val_mean_pr_auc": val_m["mean_pr_auc"],
        "val_metrics": val_m, "test_metrics": te_m, "per_scenario_test": te_sc,
        "handoff_test": ho, "reload_max_abs_diff": repro_diff,
        "ckpt_sha256": hashlib.sha256(ckpt_p.read_bytes()).hexdigest(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p64_maps = _load_p64_maps((17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29))

    print("=== PREPARING CAUSAL ENRICHED MM6 SPLITS ===", flush=True)
    tr_mm6_raw = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_mm6_raw = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_mm6_raw = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")

    # Baseline (non-zeroed GPS, original V2 features) vs Phase 24 Causal Enriched (zeroed static GPS + P24 features)
    tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24 = _enrich_split_causal(
        tr_mm6_raw, va_mm6_raw, te_mm6_raw, p64_maps, add_vision=True, zero_gps=True
    )

    MOD_P24_NOGPS = {"vision": VISION_P24, "power": POWER_P24, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
    MOD_P24_SPATIAL = {"vision": VISION_P24, "power64": (), "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
    # Additive P24 features preserving all V2 power/vision signals + zeroed GPS token + Causal Power64 + Vision dt-continuity
    MOD_P24_ADDITIVE_5TOK = {
        "vision": VISION_P24,
        "power": POWER_V2 + list(POWER64_ENG_COLS),
        "gps": GPS_FEATS,
        "lidar_2d": LIDAR_FEATS,
        "quality": QUALITY_FEATS,
    }

    exp6_runs = []
    partial_p = OUT_DIR / "exp6_7_partial.json"
    done_names = set()
    if partial_p.exists():
        loaded = json.loads(partial_p.read_text())
        exp6_runs = loaded.get("exp6_mm6", [])
        done_names = {r["name"] for r in exp6_runs}
        print(f"Resuming Exp 6 with {len(exp6_runs)} completed runs: {sorted(done_names)}", flush=True)

    specs_mm6 = [
        ("mm6_p22_base_recheck", MOD_V2, tr_mm6_raw, seq_tr_p24, va_mm6_raw, seq_va_p24, te_mm6_raw, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_V2.items()}, "gated", "tcn", d=48, dropout=0.1), 1.5e-3, 1e-4, 0.25, False, 0.0, 256, 12),
        ("mm6_reg_wd5e4_drop25", MOD_V2, tr_mm6_raw, seq_tr_p24, va_mm6_raw, seq_va_p24, te_mm6_raw, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_V2.items()}, "gated", "tcn", d=48, dropout=0.25), 1.5e-3, 5e-4, 0.25, False, 0.0, 256, 12),
        ("mm6_p24_feats_nogps", MOD_P24_NOGPS, tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_P24_NOGPS.items()}, "gated", "tcn", d=48, dropout=0.15), 1.5e-3, 2e-4, 0.20, False, 0.0, 256, 12),
        ("mm6_p24_feats_bal25", MOD_P24_NOGPS, tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_P24_NOGPS.items()}, "gated", "tcn", d=48, dropout=0.15), 1.5e-3, 2e-4, 0.20, True, 0.0, 512, 12),
        ("mm6_p24_feats_bal25_reg", MOD_P24_NOGPS, tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_P24_NOGPS.items()}, "gated", "tcn", d=48, dropout=0.25), 1.5e-3, 5e-4, 0.20, True, 0.0, 512, 12),
        ("mm6_p24_moe_tcn_bal25", MOD_P24_NOGPS, tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_P24_NOGPS.items()}, "moe", "tcn", d=48, dropout=0.20), 1.2e-3, 3e-4, 0.20, True, 0.0, 512, 12),
        ("mm6_p24_crossattn_tcn_bal25", MOD_P24_NOGPS, tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_P24_NOGPS.items()}, "cross_attn", "tcn", d=48, dropout=0.20), 1.2e-3, 3e-4, 0.20, True, 0.0, 512, 12),
        ("mm6_p24_gated_tfenc_bal25", MOD_P24_NOGPS, tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_P24_NOGPS.items()}, "gated", "tf_enc", d=48, dropout=0.20), 1.0e-3, 3e-4, 0.20, True, 0.0, 512, 12),
        ("mm6_p24_spatial_p64_bal25", MOD_P24_SPATIAL, tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24, True,
         lambda: MultimodalP24WithSpatialPower64({k: (0 if k == "power64" else len(v)) for k, v in MOD_P24_SPATIAL.items()}, "gated", "tcn", d=48, dropout=0.20), 1.2e-3, 3e-4, 0.20, True, 0.0, 512, 12),
        ("mm6_p24_additive_bal25_reg", MOD_P24_ADDITIVE_5TOK, tr_p24, seq_tr_p24, va_p24, seq_va_p24, te_p24, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_P24_ADDITIVE_5TOK.items()}, "gated", "tcn", d=48, dropout=0.25), 1.5e-3, 5e-4, 0.25, True, 0.0, 512, 12),
        ("mm6_v2_bal25_reg_wd5e4", MOD_V2, tr_mm6_raw, seq_tr_p24, va_mm6_raw, seq_va_p24, te_mm6_raw, seq_te_p24, False,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_V2.items()}, "gated", "tcn", d=48, dropout=0.25), 1.5e-3, 5e-4, 0.25, True, 0.0, 512, 12),
    ]

    print("\n=== EXPERIMENT 6 (MM6): MULTIMODAL FUSION & REGULARIZATION MATRIX ===", flush=True)
    for name, md, tr_e, sq_tr, va_e, sq_va, te_e, sq_te, has64, ctor, lr, wd, mdr, bal, foc, bs, epn in specs_mm6:
        if name in done_names:
            continue
        r = _train_mm_model(name, ctor, md, tr_e, sq_tr, va_e, sq_va, te_e, sq_te, has_p64=has64, lr=lr, wd=wd, mod_dropout=mdr, bal_sampler=bal, focal_gamma=foc, batch_size=bs, epochs=epn, seed=0, device=device)
        exp6_runs.append(r)
        m1 = r["test_metrics"]["y_1"]
        sc_txt = ", ".join(f"{k}={v['y_1']['pr_auc']:.4f}" for k, v in r["per_scenario_test"].items())
        print(f"  [{name:28s}] Val_y1={r['val_y1_pr_auc']:.4f} Mean={r['val_mean_pr_auc']:.4f} | Test_y1={m1['pr_auc']:.4f} ({sc_txt}) F1={m1['f1']:.4f} ECE={m1['ece']:.4f} FA/m={r['handoff_test']['fa_per_min']}", flush=True)
        atomic_write_json({"exp6_mm6": exp6_runs}, partial_p)

    # Free MM6 before ALL11
    del tr_mm6_raw, va_mm6_raw, te_mm6_raw, tr_p24, va_p24, te_p24
    gc.collect()

    print("\n=== EXPERIMENT 7A (ALL11): 6-SCENARIO SENSOR FUSION WITH POWER-64 + NO STATIC GPS ===", flush=True)
    tr_11_raw = pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl")
    va_11_raw = pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl")
    te_11_raw = pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl")
    tr_11, seq_tr_11, va_11, seq_va_11, te_11, seq_te_11 = _enrich_split_causal(
        tr_11_raw, va_11_raw, te_11_raw, p64_maps, add_vision=False, zero_gps=True
    )
    MOD_11_BASE = {"power": POWER_FEATS, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS}
    MOD_11_P24 = {"power": list(POWER64_ENG_COLS), "lidar_2d": LIDAR_FEATS}

    exp7_all11 = []
    specs_all11 = [
        ("all11_p22_base", MOD_11_BASE, tr_11_raw, seq_tr_11, va_11_raw, seq_va_11, te_11_raw, seq_te_11,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_11_BASE.items()}, "gated", "tcn", d=48), 1.5e-3, 1e-4, 0.25, False, 1024, 8),
        ("all11_p24_l2d_pwr64_nogps", MOD_11_P24, tr_11, seq_tr_11, va_11, seq_va_11, te_11, seq_te_11,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_11_P24.items()}, "gated", "tcn", d=48, dropout=0.15), 1.5e-3, 2e-4, 0.15, False, 1024, 10),
        ("all11_p24_l2d_pwr64_bal25", MOD_11_P24, tr_11, seq_tr_11, va_11, seq_va_11, te_11, seq_te_11,
         lambda: FusionTemporalModel({m: len(c) for m, c in MOD_11_P24.items()}, "gated", "tcn", d=48, dropout=0.20), 1.5e-3, 3e-4, 0.15, True, 1024, 10),
    ]
    for name, md, tr_e, sq_tr, va_e, sq_va, te_e, sq_te, ctor, lr, wd, mdr, bal, bs, epn in specs_all11:
        r = _train_mm_model(name, ctor, md, tr_e, sq_tr, va_e, sq_va, te_e, sq_te, has_p64=False, lr=lr, wd=wd, mod_dropout=mdr, bal_sampler=bal, focal_gamma=0.0, batch_size=bs, epochs=epn, seed=0, device=device)
        exp7_all11.append(r)
        m1 = r["test_metrics"]["y_1"]
        sc_txt = ", ".join(f"{k}={v['y_1']['pr_auc']:.4f}" for k, v in r["per_scenario_test"].items())
        print(f"  [{name:28s}] Val_y1={r['val_y1_pr_auc']:.4f} | Test_y1={m1['pr_auc']:.4f} ({sc_txt}) ECE={m1['ece']:.4f} FA/m={r['handoff_test']['fa_per_min']}", flush=True)
        atomic_write_json({"exp6_mm6": exp6_runs, "exp7a_all11": exp7_all11}, partial_p)

    atomic_write_json({"exp6_mm6": exp6_runs, "exp7a_all11": exp7_all11}, OUT_DIR / "exp6_7a_summary.json")
    print(f"Saved {OUT_DIR / 'exp6_7a_summary.json'}")


if __name__ == "__main__":
    main()
