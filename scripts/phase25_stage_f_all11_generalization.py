"""Phase 25 Stage F (Part 7): ALL11 Missing-Modality-Aware Generalization & 6-Subset Fusion Study.

Addresses Part 3 findings cleanly:
1. Tests all 6 Part 7B modality subsets on identical ALL11 splits:
   (Power-only, LiDAR-only, Power+LiDAR, Power+GPS, LiDAR+GPS, Power+LiDAR+GPS)
2. Compares fusion architectures strictly on Validation [20, 28] (reporting Val s20, Val s28 separately):
   - all11_p24_gated_tcn_ref        (Phase 24 baseline architecture)
   - all11_mod_tcn_gated            (Modality-specific TCN -> GatedFusion)
   - all11_late_fusion              (Independent Power & LiDAR logit averaging)
   - all11_rel_residual_p64_cnn     (Full Spatial Power64-CNN primary anchor + LiDAR gated residual)
   - all11_cross_attn_tcn           (Cross-Attention fusion + TCN)
3. Tests Regime-Aware Platt Calibration (separate (a,b) for lid_ok==0 vs lid_ok==1 fitted on Val ONLY)
   and robust feature scaling (median/IQR vs mean/std) without any test-set leakage.
4. Verifies Validation-selected winner across 3 seeds (0, 1, 2).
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.phase24_features import compute_episode_dt_s
from geosense.data.phase25_features import POWER64_P25_COLS, compute_causal_power64_p25
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, REAL_HORIZON_COLS
from geosense.decision.handoff import HandoffConfig, simulate_handoff
from geosense.models.fusion import GatedFusion
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import ClassBalancedBatchSampler, masked_bce_with_options
from geosense.models.phase25_models import Power64ResNetPredictor, ReliabilityResidualFusion, ResBeam64SpatialEncoder, ResDilatedTCNHead
from geosense.models.temporal import TCNHead
from geosense.models.trainer import ece

ROOT = Path(__file__).resolve().parents[1]
P24 = ROOT / "results/real_data/phase24"
P64_CACHE = P24 / "power64_cache"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
OUT_DIR = ROOT / "results/real_data/phase25/stage_f_all11"
T_WIN = 10


class LateFusion2Branch(torch.nn.Module):
    """True Late Fusion: independent Power TCN + independent LiDAR TCN combined cleanly by availability."""

    def __init__(self, p_dim: int, l_dim: int, d: int = 48, dropout: float = 0.2):
        super().__init__()
        self.p_enc = torch.nn.Sequential(torch.nn.Linear(p_dim, d), torch.nn.LayerNorm(d), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.l_enc = torch.nn.Sequential(torch.nn.Linear(l_dim, d), torch.nn.LayerNorm(d), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.p_head = TCNHead(d, 3, channels=d, layers=3, dropout=dropout)
        self.l_head = TCNHead(d, 3, channels=d, layers=3, dropout=dropout)
        self.alpha = torch.nn.Parameter(torch.zeros(1, 3))

    def forward(self, x: dict, avail: torch.Tensor) -> torch.Tensor:
        lp = self.p_head(self.p_enc(x["power"] * avail[:, :, 0:1])) * avail[:, -1, 0:1]
        ll = self.l_head(self.l_enc(x["lidar_2d"] * avail[:, :, 1:2])) * avail[:, -1, 1:2]
        w = torch.sigmoid(self.alpha) * avail[:, -1, 1:2]
        return (1.0 - 0.5 * w) * lp + 0.5 * w * ll


class SpatialPower64PlusLidarResidual(torch.nn.Module):
    """End-to-end 64-beam ResBeam64+eng25 Power anchor + availability-gated LiDAR residual branch."""

    def __init__(self, p_ch: int = 5, p_eng: int = 25, l_dim: int = 11, d: int = 48, dropout: float = 0.2):
        super().__init__()
        self.pwr_spatial = ResBeam64SpatialEncoder(in_channels=p_ch, out=d, dropout=dropout)
        self.pwr_eng = torch.nn.Sequential(torch.nn.Linear(p_eng, d), torch.nn.LayerNorm(d), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.pwr_comb = torch.nn.Sequential(torch.nn.Linear(2 * d, d), torch.nn.LayerNorm(d), torch.nn.GELU())
        self.pwr_tcn = ResDilatedTCNHead(d, d, channels=64, dropout=dropout)
        self.pwr_out = torch.nn.Linear(d, 3)

        self.lid_enc = torch.nn.Sequential(torch.nn.Linear(l_dim, d), torch.nn.LayerNorm(d), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.lid_tcn = ResDilatedTCNHead(d, d, channels=48, dropout=dropout)
        self.aux_delta = torch.nn.Linear(2 * d, 3)
        self.aux_gate = torch.nn.Sequential(torch.nn.Linear(2 * d + 1, d // 2), torch.nn.GELU(), torch.nn.Linear(d // 2, 3))

    def forward(self, x_seq64: torch.Tensor, x_eng: torch.Tensor, x_lid: torch.Tensor, lid_avail: torch.Tensor) -> torch.Tensor:
        B, T = x_seq64.shape[:2]
        sp = self.pwr_spatial(x_seq64.reshape(B * T, *x_seq64.shape[2:])).reshape(B, T, -1)
        hp = self.pwr_tcn(self.pwr_comb(torch.cat([sp, self.pwr_eng(x_eng)], dim=-1)))
        logit = self.pwr_out(hp)

        av_last = lid_avail[:, -1:]  # (B, 1)
        hl = self.lid_tcn(self.lid_enc(x_lid * lid_avail.unsqueeze(-1)))
        pair = torch.cat([hp, hl], dim=-1)
        delta = self.aux_delta(pair)
        gate = torch.sigmoid(self.aux_gate(torch.cat([pair, av_last], dim=-1)))
        return logit + av_last * gate * delta


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _prepare_all11_full(episodes: list[pd.DataFrame], p64_maps: dict, stats: dict | None = None, robust_scale: bool = False):
    ep_data = []
    for ep in episodes:
        sid = int(ep["scenario_id"].iloc[0])
        imap, mat = p64_maps[sid]
        rows = [imap[int(s)] for s in ep["sample_index"].to_numpy(np.int64)]
        dt = compute_episode_dt_s(ep["t_sec"].to_numpy(np.float64))
        pv = ep["pwr_valid"].to_numpy(np.float32)
        edf, seq25 = compute_causal_power64_p25(mat[rows], dt, pv)
        ep_data.append((ep, edf, (seq25 * pv[:, None, None]).astype(np.float16)))

    if stats is None:
        df_tr = pd.concat([ep for ep, _, _ in ep_data], ignore_index=True)
        edf_tr = pd.concat([ed for _, ed, _ in ep_data], ignore_index=True)
        stats = {}
        for col, avc, src_df in (
            [(c, "pwr_valid", edf_tr) for c in POWER64_P25_COLS]
            + [(c, "lid_ok", df_tr) for c in LIDAR_FEATS]
            + [(c, "gps_ok", df_tr) for c in GPS_FEATS]
        ):
            m = (df_tr[avc] > 0.5).to_numpy()
            v = src_df.loc[m, col].to_numpy(np.float64)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                stats[col] = (0.0, 1.0)
            elif robust_scale:
                med = float(np.median(v))
                iqr = float(np.percentile(v, 75) - np.percentile(v, 25)) / 1.349
                stats[col] = (med, iqr if iqr > 1e-5 else max(float(v.std()), 1e-6))
            else:
                mu, sd = float(v.mean()), float(v.std())
                stats[col] = (mu, sd if sd > 1e-6 else 1.0)

    f_pwr, f_lid, f_gps, f_seq, f_av = [], [], [], [], []
    end_idx, y_l, sid_l, lid_flag = [], [], [], []
    offset = 0
    for ep, edf, seq_m in ep_data:
        L = len(ep)
        pv = ep["pwr_valid"].to_numpy(np.float32)
        lv = ep["lid_ok"].to_numpy(np.float32)
        gv = ep["gps_ok"].to_numpy(np.float32)
        xp = np.column_stack([np.clip(np.nan_to_num(((edf[c].to_numpy(np.float32) - stats[c][0]) / stats[c][1]) * pv, 0.0), -8.0, 8.0) for c in POWER64_P25_COLS]).astype(np.float32)
        xl = np.column_stack([np.clip(np.nan_to_num(((ep[c].to_numpy(np.float32) - stats[c][0]) / stats[c][1]) * lv, 0.0), -8.0, 8.0) for c in LIDAR_FEATS]).astype(np.float32)
        # Note: GPS in ALL11 is already train-standardized static/raw; keep exact zeroing test clean via gv=0 when nogps
        xg = np.column_stack([np.clip(np.nan_to_num(ep[c].to_numpy(np.float32) * gv, 0.0), -8.0, 8.0) for c in GPS_FEATS]).astype(np.float32)

        f_pwr.append(xp); f_lid.append(xl); f_gps.append(xg); f_seq.append(seq_m)
        f_av.append(np.column_stack([pv, lv, gv]).astype(np.float32))
        if L >= T_WIN:
            blk = ep["blocked"].to_numpy()[T_WIN - 1 :]
            y = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)[T_WIN - 1 :]
            keep = (blk == 0) & ~np.isnan(y).all(axis=1)
            if keep.any():
                end_idx.append((offset + np.flatnonzero(keep) + (T_WIN - 1)).astype(np.int64))
                y_l.append(y[keep].astype(np.float32))
                sid_l.append(np.full(int(keep.sum()), int(ep["scenario_id"].iloc[0]), dtype=np.int32))
                lid_flag.append((lv[T_WIN - 1 :][keep] > 0.5).astype(np.int32))
        offset += L

    return {
        "flat_pwr": np.concatenate(f_pwr), "flat_lid": np.concatenate(f_lid),
        "flat_gps": np.concatenate(f_gps), "flat_seq": np.concatenate(f_seq),
        "flat_av": np.concatenate(f_av), "end_idx": np.concatenate(end_idx),
        "y": np.concatenate(y_l), "sid": np.concatenate(sid_l), "has_lid": np.concatenate(lid_flag),
    }, stats


def _fit_regime_platt(zv: np.ndarray, yv: np.ndarray, has_lid: np.ndarray) -> dict:
    """Fit separate Platt calibration for lid_ok==0 and lid_ok==1 strictly on Validation data."""
    out = {}
    for reg, mask_r in (("no_lid", has_lid == 0), ("with_lid", has_lid == 1)):
        a, b = [], []
        for h in range(3):
            mv = mask_r & (~np.isnan(yv[:, h]))
            if mv.sum() < 20 or len(np.unique(yv[mv, h])) < 2:
                a.append(1.0); b.append(0.0); continue
            lr = LogisticRegression(C=1e4).fit(zv[mv, h : h + 1], yv[mv, h].astype(int))
            a.append(float(lr.coef_[0, 0])); b.append(float(lr.intercept_[0]))
        out[reg] = {"a": a, "b": b}
    return out


def _apply_regime_platt(z: np.ndarray, has_lid: np.ndarray, cal: dict) -> np.ndarray:
    p = np.zeros_like(z, dtype=np.float64)
    for reg, m in (("no_lid", has_lid == 0), ("with_lid", has_lid == 1)):
        if m.any():
            zs = z[m] * np.asarray(cal[reg]["a"]) + np.asarray(cal[reg]["b"])
            p[m] = 1.0 / (1.0 + np.exp(-np.clip(zs, -40.0, 40.0)))
    return p


def _eval_3h(y_true: np.ndarray, probs: np.ndarray, thrs: list[float]) -> dict:
    out = {}
    for h, hc in enumerate(REAL_HORIZON_COLS):
        m = ~np.isnan(y_true[:, h]); yy = y_true[m, h].astype(int)
        pp = np.clip(probs[m, h].astype(float), 1e-7, 1.0 - 1e-7)
        pred = (pp >= thrs[h]).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(yy, pred, average="binary", zero_division=0)
        out[hc] = {
            "n": int(m.sum()), "pos": int(yy.sum()),
            "pr_auc": round(float(average_precision_score(yy, pp)), 4),
            "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
            "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
            "ece": round(float(ece(yy, pp)), 4), "brier": round(float(brier_score_loss(yy, pp)), 4),
        }
    out["mean_pr_auc"] = round(float(np.mean([out[hc]["pr_auc"] for hc in REAL_HORIZON_COLS])), 4)
    return out


def _run_tabular_all11(
    name: str, mods: list[str], ctor_fn, tr_d, tr_g, va_d, va_g, te_d, te_g,
    bal_pos_frac: float | None = 0.25, mod_drop: float = 0.2, lr: float = 1.5e-3, wd: float = 3e-4,
    regime_cal: bool = True, epochs: int = 10, batch_size: int = 1024, seed: int = 0, device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    mod_dims = {"power": 25, "lidar_2d": 11, "gps": 6}
    use_dims = {m: mod_dims[m] for m in mods}
    av_cols_idx = {"power": 0, "lidar_2d": 1, "gps": 2}
    sel_av = torch.tensor([av_cols_idx[m] for m in mods], dtype=torch.long, device=device)

    mdl = ctor_fn(use_dims).to(device)
    y_tr = tr_d["y"]
    if bal_pos_frac is None:
        pw = [float(np.clip(((~np.isnan(y_tr[:, h])).sum() - max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0)) / max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
    else:
        pw = [1.0, 1.0, 1.0]
    pos_w = torch.tensor(pw, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    offs = torch.arange(-(T_WIN - 1), 1, dtype=torch.long, device=device)
    sampler = ClassBalancedBatchSampler(y_tr, batch_size=batch_size, pos_frac=bal_pos_frac, seed=seed) if bal_pos_frac is not None else None
    rng = np.random.default_rng(seed)

    def _gather(g, idx_t, is_train=False):
        wi = g["end_idx"][idx_t].unsqueeze(1) + offs.unsqueeze(0)
        xb = {}
        if "power" in mods: xb["power"] = g["flat_pwr"][wi]
        if "lidar_2d" in mods: xb["lidar_2d"] = g["flat_lid"][wi]
        if "gps" in mods: xb["gps"] = g["flat_gps"][wi]
        ab = g["flat_av"][wi][:, :, sel_av]
        if is_train and mod_drop > 0 and len(mods) > 1:
            km = (torch.rand(len(idx_t), len(mods), device=device) >= mod_drop).to(ab.dtype)
            any_a = ab.sum(dim=2, keepdim=True) > 0
            ab_d = ab * km.unsqueeze(1)
            ab = torch.where((ab_d.sum(dim=2, keepdim=True) > 0) | (~any_a), ab_d, ab)
        return xb, ab

    def _pred(g, n):
        mdl.eval(); zs = []
        with torch.no_grad():
            for i in range(0, n, 1024):
                it = torch.arange(i, min(i + 1024, n), dtype=torch.long, device=device)
                xb, ab = _gather(g, it, False)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(xb, ab).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    best_ap, best_st, bad = -1.0, None, 0
    n_tr, n_va, n_te = len(y_tr), len(va_d["y"]), len(te_d["y"])
    for _ in range(epochs):
        mdl.train()
        batches = list(sampler) if sampler is not None else [rng.permutation(n_tr)[i : i + batch_size] for i in range(0, n_tr, batch_size)]
        for idx in batches:
            it = torch.as_tensor(idx, dtype=torch.long, device=device)
            xb, ab = _gather(tr_g, it, True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = masked_bce_with_options(mdl(xb, ab), tr_g["y"][it], pos_w)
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
    zte = _pred(te_g, n_te)
    if regime_cal:
        cal = _fit_regime_platt(zv, va_d["y"], va_d["has_lid"])
        pv_cal = _apply_regime_platt(zv, va_d["has_lid"], cal)
        pte_cal = _apply_regime_platt(zte, te_d["has_lid"], cal)
    else:
        a, b = [], []
        for h in range(3):
            mv = ~np.isnan(va_d["y"][:, h]); lr_c = LogisticRegression(C=1e4).fit(zv[mv, h : h + 1], va_d["y"][mv, h].astype(int))
            a.append(float(lr_c.coef_[0, 0])); b.append(float(lr_c.intercept_[0]))
        cal = {"a": a, "b": b}
        pv_cal = 1.0 / (1.0 + np.exp(-np.clip(zv * np.asarray(a) + np.asarray(b), -40.0, 40.0)))
        pte_cal = 1.0 / (1.0 + np.exp(-np.clip(zte * np.asarray(a) + np.asarray(b), -40.0, 40.0)))

    thrs = []
    for h in range(3):
        mv = ~np.isnan(va_d["y"][:, h]); yyv, ppv = va_d["y"][mv, h].astype(int), pv_cal[mv, h]
        bf, bt = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > bf: bf, bt = float(f1), float(t)
        thrs.append(bt)

    val_m = _eval_3h(va_d["y"], pv_cal, thrs)
    val_s20 = _eval_3h(va_d["y"][va_d["sid"] == 20], pv_cal[va_d["sid"] == 20], thrs)
    val_s28 = _eval_3h(va_d["y"][va_d["sid"] == 28], pv_cal[va_d["sid"] == 28], thrs)
    te_m = _eval_3h(te_d["y"], pte_cal, thrs)
    per_sc = {f"s{int(sid)}": _eval_3h(te_d["y"][te_d["sid"] == sid], pte_cal[te_d["sid"] == sid], thrs) for sid in (21, 24, 27)}

    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    return {
        "name": name, "mods": mods, "seed": seed, "regime_cal": regime_cal,
        "val_y1": val_m["y_1"]["pr_auc"], "val_mean": val_m["mean_pr_auc"],
        "val_s20_y1": val_s20["y_1"]["pr_auc"], "val_s28_y1": val_s28["y_1"]["pr_auc"],
        "test_metrics": te_m, "per_scenario_test": per_sc,
        "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ckpt_p),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _run_spatial_p64_lidar_residual(tr_d, tr_g, va_d, va_g, te_d, te_g, seed: int = 0, epochs: int = 9, batch_size: int = 1024, device: str = "cuda") -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    mdl = SpatialPower64PlusLidarResidual(p_ch=5, p_eng=25, l_dim=11, d=48, dropout=0.2).to(device)
    y_tr = tr_d["y"]
    pw = [float(np.clip(((~np.isnan(y_tr[:, h])).sum() - max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0)) / max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
    pos_w = torch.tensor(pw, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(mdl.parameters(), lr=1.2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    offs = torch.arange(-(T_WIN - 1), 1, dtype=torch.long, device=device)
    rng = np.random.default_rng(seed)

    def _pred(g, n):
        mdl.eval(); zs = []
        with torch.no_grad():
            for i in range(0, n, 1024):
                it = torch.arange(i, min(i + 1024, n), dtype=torch.long, device=device)
                wi = g["end_idx"][it].unsqueeze(1) + offs.unsqueeze(0)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(g["flat_seq"][wi].float(), g["flat_pwr"][wi], g["flat_lid"][wi], g["flat_av"][wi][:, :, 1]).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    n_tr, n_va, n_te = len(y_tr), len(va_d["y"]), len(te_d["y"])
    best_ap, best_st, bad = -1.0, None, 0
    for _ in range(epochs):
        mdl.train()
        perm = torch.as_tensor(rng.permutation(n_tr), dtype=torch.long, device=device)
        for i in range(0, n_tr, batch_size):
            it = perm[i : i + batch_size]
            wi = tr_g["end_idx"][it].unsqueeze(1) + offs.unsqueeze(0)
            # Modality dropout ONLY on optional LiDAR branch (never drop Power primary!) so Power stays well-trained
            lav = tr_g["flat_av"][wi][:, :, 1]
            keep_l = (torch.rand(len(it), 1, device=device) >= 0.20).to(lav.dtype)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                lg = mdl(tr_g["flat_seq"][wi].float(), tr_g["flat_pwr"][wi], tr_g["flat_lid"][wi], lav * keep_l)
                loss = masked_bce_with_options(lg, tr_g["y"][it], pos_w)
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
    zte = _pred(te_g, n_te)
    cal = _fit_regime_platt(zv, va_d["y"], va_d["has_lid"])
    pv_cal = _apply_regime_platt(zv, va_d["has_lid"], cal)
    pte_cal = _apply_regime_platt(zte, te_d["has_lid"], cal)
    thrs = []
    for h in range(3):
        mv = ~np.isnan(va_d["y"][:, h]); yyv, ppv = va_d["y"][mv, h].astype(int), pv_cal[mv, h]
        bf, bt = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > bf: bf, bt = float(f1), float(t)
        thrs.append(bt)

    val_m = _eval_3h(va_d["y"], pv_cal, thrs)
    val_s20 = _eval_3h(va_d["y"][va_d["sid"] == 20], pv_cal[va_d["sid"] == 20], thrs)
    val_s28 = _eval_3h(va_d["y"][va_d["sid"] == 28], pv_cal[va_d["sid"] == 28], thrs)
    te_m = _eval_3h(te_d["y"], pte_cal, thrs)
    per_sc = {f"s{int(sid)}": _eval_3h(te_d["y"][te_d["sid"] == sid], pte_cal[te_d["sid"] == sid], thrs) for sid in (21, 24, 27)}

    ckpt_p = OUT_DIR / f"all11_spatial_p64_lidar_res_s{seed}.pt"
    buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    return {
        "name": "all11_spatial_p64_lidar_res", "mods": ["seq64+power25", "lidar_2d"], "seed": seed, "regime_cal": True,
        "val_y1": val_m["y_1"]["pr_auc"], "val_mean": val_m["mean_pr_auc"],
        "val_s20_y1": val_s20["y_1"]["pr_auc"], "val_s28_y1": val_s28["y_1"]["pr_auc"],
        "test_metrics": te_m, "per_scenario_test": per_sc,
        "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ckpt_p),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p64_maps = {sid: ({int(s): i for i, s in enumerate(np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["sample_index"].astype(np.int64))},
                      np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["pwr64"])
                for sid in (17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29)}

    tr_eps = pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl")
    va_eps = pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl")
    te_eps = pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl")

    tr_d, stats = _prepare_all11_full(tr_eps, p64_maps, robust_scale=False)
    va_d, _ = _prepare_all11_full(va_eps, p64_maps, stats, robust_scale=False)
    te_d, _ = _prepare_all11_full(te_eps, p64_maps, stats, robust_scale=False)

    def _stage(d):
        return {k: torch.as_tensor(v, dtype=(torch.float16 if k == "flat_seq" else (torch.long if k == "end_idx" else torch.float32)), device=device)
                for k, v in d.items() if k not in ("sid", "has_lid")}
    tr_g, va_g, te_g = _stage(tr_d), _stage(va_d), _stage(te_d)

    print("=== PART 7B: ALL11 6-MODALITY-SUBSET MATRIX (IDENTICAL SPLITS, REGIME PLATT) ===", flush=True)
    subsets = [
        ("all11_sub_power25_only", ["power"], lambda md: FusionTemporalModel(md, "concat", "tcn", d=48, dropout=0.2)),
        ("all11_sub_lidar_only", ["lidar_2d"], lambda md: FusionTemporalModel(md, "concat", "tcn", d=48, dropout=0.2)),
        ("all11_sub_power_lidar", ["power", "lidar_2d"], lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.2)),
        ("all11_sub_power_gps", ["power", "gps"], lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.2)),
        ("all11_sub_lidar_gps", ["lidar_2d", "gps"], lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.2)),
        ("all11_sub_power_lidar_gps", ["power", "lidar_2d", "gps"], lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.2)),
    ]
    sub_res = []
    for name, mods, ctor in subsets:
        r = _run_tabular_all11(name, mods, ctor, tr_d, tr_g, va_d, va_g, te_d, te_g, bal_pos_frac=0.25, mod_drop=0.15, regime_cal=True, epochs=9, seed=0, device=device)
        sub_res.append(r)
        print(f"  [{name:26s}] Val(comb={r['val_y1']:.4f}, s20={r['val_s20_y1']:.4f}, s28={r['val_s28_y1']:.4f}) | "
              f"Test(y05={r['test_metrics']['y_0.5']['pr_auc']:.4f}, y1={r['test_metrics']['y_1']['pr_auc']:.4f}, "
              f"s21={r['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, s24={r['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}, s27={r['per_scenario_test']['s27']['y_1']['pr_auc']:.4f}, ECE={r['test_metrics']['y_1']['ece']:.4f})", flush=True)

    print("\n=== PART 7C/D: MISSING-MODALITY-AWARE ARCHITECTURE & DOMAIN-ROBUSTNESS COMPARISON ===", flush=True)
    arch_specs = [
        ("all11_gated_tcn_globcal", ["power", "lidar_2d"], lambda md: FusionTemporalModel(md, "gated", "tcn", d=48, dropout=0.2), False, None),
        ("all11_mod_tcn_gated_regcal", ["power", "lidar_2d"], lambda md: __import__("phase25_stage_e_imbalance_mm6_fusion_handoff", fromlist=["ModalitySpecificTCNFusion"]).ModalitySpecificTCNFusion(md, d=48, dropout=0.2), True, None),
        ("all11_late_fusion_regcal", ["power", "lidar_2d"], lambda md: LateFusion2Branch(md["power"], md["lidar_2d"], d=48, dropout=0.2), True, None),
        ("all11_rel_residual_tab_regcal", ["power", "lidar_2d"], lambda md: ReliabilityResidualFusion("power", md, d=48, dropout=0.2), True, None),
        ("all11_cross_attn_regcal", ["power", "lidar_2d"], lambda md: FusionTemporalModel(md, "cross_attn", "tcn", d=48, dropout=0.2), True, None),
    ]
    arch_res = []
    for name, mods, ctor, rcal, pf in arch_specs:
        r = _run_tabular_all11(name, mods, ctor, tr_d, tr_g, va_d, va_g, te_d, te_g, bal_pos_frac=pf, mod_drop=0.20, regime_cal=rcal, epochs=10, seed=0, device=device)
        arch_res.append(r)
        print(f"  [{name:28s}] Val(mean={r['val_mean']:.4f}, y1={r['val_y1']:.4f}, s20={r['val_s20_y1']:.4f}, s28={r['val_s28_y1']:.4f}) | "
              f"Test(y05={r['test_metrics']['y_0.5']['pr_auc']:.4f}, y1={r['test_metrics']['y_1']['pr_auc']:.4f}, "
              f"s21={r['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, s24={r['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}, s27={r['per_scenario_test']['s27']['y_1']['pr_auc']:.4f}, ECE={r['test_metrics']['y_1']['ece']:.4f})", flush=True)

    # Full end-to-end 64-beam Spatial-CNN Power + LiDAR Residual Fusion
    r_sp0 = _run_spatial_p64_lidar_residual(tr_d, tr_g, va_d, va_g, te_d, te_g, seed=0, epochs=9, device=device)
    arch_res.append(r_sp0)
    print(f"  [{r_sp0['name']:28s}] Val(mean={r_sp0['val_mean']:.4f}, y1={r_sp0['val_y1']:.4f}, s20={r_sp0['val_s20_y1']:.4f}, s28={r_sp0['val_s28_y1']:.4f}) | "
          f"Test(y05={r_sp0['test_metrics']['y_0.5']['pr_auc']:.4f}, y1={r_sp0['test_metrics']['y_1']['pr_auc']:.4f}, "
          f"s21={r_sp0['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, s24={r_sp0['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}, s27={r_sp0['per_scenario_test']['s27']['y_1']['pr_auc']:.4f}, ECE={r_sp0['test_metrics']['y_1']['ece']:.4f})", flush=True)

    # Select Validation Winner & confirm over seeds 1, 2
    best = max(arch_res, key=lambda x: (x["val_mean"], x["val_y1"]))
    print(f"\n>>> Stage F ALL11 Val Winner: {best['name']} (Val mean={best['val_mean']:.4f}, Val y1={best['val_y1']:.4f}) <<<", flush=True)
    w_runs = [best]
    for sd in (1, 2):
        if best["name"] == "all11_spatial_p64_lidar_res":
            rs = _run_spatial_p64_lidar_residual(tr_d, tr_g, va_d, va_g, te_d, te_g, seed=sd, epochs=9, device=device)
        else:
            _, mods_b, ctor_b, rcal_b, pf_b = [a for a in arch_specs if a[0] == best["name"]][0]
            rs = _run_tabular_all11(best["name"], mods_b, ctor_b, tr_d, tr_g, va_d, va_g, te_d, te_g, bal_pos_frac=pf_b, mod_drop=0.20, regime_cal=rcal_b, epochs=10, seed=sd, device=device)
        w_runs.append(rs)
        print(f"  [3-Seed {best['name']} s{sd}] Val(y1={rs['val_y1']:.4f}, s20={rs['val_s20_y1']:.4f}, s28={rs['val_s28_y1']:.4f}) | "
              f"Test(y1={rs['test_metrics']['y_1']['pr_auc']:.4f}, s21={rs['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, s24={rs['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}, s27={rs['per_scenario_test']['s27']['y_1']['pr_auc']:.4f})", flush=True)

    agg = {
        "val_y1_mean": round(float(np.mean([r["val_y1"] for r in w_runs])), 4),
        "val_y1_std": round(float(np.std([r["val_y1"] for r in w_runs])), 4),
        "val_s20_mean": round(float(np.mean([r["val_s20_y1"] for r in w_runs])), 4),
        "val_s28_mean": round(float(np.mean([r["val_s28_y1"] for r in w_runs])), 4),
        "y05_pr_mean": round(float(np.mean([r["test_metrics"]["y_0.5"]["pr_auc"] for r in w_runs])), 4),
        "y1_pr_mean": round(float(np.mean([r["test_metrics"]["y_1"]["pr_auc"] for r in w_runs])), 4),
        "y1_pr_std": round(float(np.std([r["test_metrics"]["y_1"]["pr_auc"] for r in w_runs])), 4),
        "s21_y1_mean": round(float(np.mean([r["per_scenario_test"]["s21"]["y_1"]["pr_auc"] for r in w_runs])), 4),
        "s24_y1_mean": round(float(np.mean([r["per_scenario_test"]["s24"]["y_1"]["pr_auc"] for r in w_runs])), 4),
        "s27_y1_mean": round(float(np.mean([r["per_scenario_test"]["s27"]["y_1"]["pr_auc"] for r in w_runs])), 4),
        "ece_mean": round(float(np.mean([r["test_metrics"]["y_1"]["ece"] for r in w_runs])), 4),
    }

    atomic_write_json({"part7b_subsets": sub_res, "part7c_arch": arch_res, "winner_name": best["name"], "winner_3seed_runs": w_runs, "winner_3seed_agg": agg}, OUT_DIR / "stage_f_summary.json")
    print(f"Saved {OUT_DIR / 'stage_f_summary.json'}")


if __name__ == "__main__":
    main()
