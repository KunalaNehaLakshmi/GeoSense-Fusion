"""Phase 24 Controlled Experiments 3 & 4A (Memory-Efficient GPU-Indexed 64-Beam Edition):
- Loads finished MM6 64-beam results if present in exp3_4a_partial.json
- Runs ALL11 64-beam power models via zero-duplication GPU episode-frame indexing (449 MB vs 14 GB!)
- Runs Exp 4A GPS static-coordinate shortcut audit on MM6 & ALL11
"""
from __future__ import annotations

import gc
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
from geosense.data.phase24_features import POWER64_ENG_COLS, compute_causal_power64, compute_episode_dt_s
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import Power64HybridPredictor, masked_bce_with_options
from geosense.models.temporal import GRUHead, TCNHead
from geosense.models.trainer import TrainConfig, build_arrays, ece, fit, predict_proba

ROOT = Path(__file__).resolve().parents[1]
P64_CACHE = ROOT / "results/real_data/phase24/power64_cache"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
OUT_DIR = ROOT / "results/real_data/phase24/exp3_4a"
T_WIN = 10

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]
MOD_V2 = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
MOD_ALL11 = {"power": POWER_FEATS, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _load_p64_maps(sids: tuple[int, ...]) -> dict[int, tuple[dict[int, int], np.ndarray]]:
    out = {}
    for sid in sids:
        z = np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")
        sidx = z["sample_index"].astype(np.int64)
        idx_map = {int(s): i for i, s in enumerate(sidx)}
        out[sid] = (idx_map, z["pwr64"])
    return out


def _prepare_split_indexed(episodes: list[pd.DataFrame], p64_maps: dict, eng_stats: dict | None = None):
    """Build compact flat per-frame arrays + valid window end-indices (zero T-fold memory duplication!)."""
    # Compute causal 64-beam features & raw log1p within each episode independently
    ep_tuples = []
    for ep in episodes:
        sid = int(ep["scenario_id"].iloc[0])
        idx_map, mat = p64_maps[sid]
        rows = [idx_map[int(s)] for s in ep["sample_index"].to_numpy(np.int64)]
        pwr64_ep = mat[rows]
        dt_ep = compute_episode_dt_s(ep["t_sec"].to_numpy(np.float64))
        pv = ep["pwr_valid"].to_numpy(np.float32)
        eng_df, seq64 = compute_causal_power64(pwr64_ep, dt_ep, pv)

        valid_b = np.isfinite(pwr64_ep) & (pv[:, None] > 0.5)
        raw_log = np.zeros((len(ep), 2, 64), dtype=np.float32)
        raw_log[:, 0, :] = np.where(valid_b, np.log1p(np.maximum(pwr64_ep, 0.0) * 10.0), 0.0)
        raw_log[:, 1, :] = valid_b.astype(np.float32)

        ep_new = ep.copy().reset_index(drop=True)
        for col in eng_df.columns:
            ep_new[col] = eng_df[col].to_numpy(np.float32)
        ep_tuples.append((ep_new, seq64 * pv[:, None, None], raw_log * pv[:, None, None]))

    if eng_stats is None:
        df_tr = pd.concat([e for e, _, _ in ep_tuples], ignore_index=True)
        m = (df_tr["pwr_valid"] > 0.5).to_numpy()
        eng_stats = {}
        for c in POWER64_ENG_COLS:
            v = df_tr.loc[m, c].to_numpy(np.float64)
            v = v[np.isfinite(v)]
            mu = float(v.mean()) if len(v) else 0.0
            sd = float(v.std()) if len(v) else 1.0
            eng_stats[c] = (mu, sd if sd > 1e-6 else 1.0)

    flat_14, flat_eng, flat_seq, flat_raw = [], [], [], []
    end_idx, y_list, sid_list = [], [], []
    offset = 0
    for ep, seq_m, raw_m in ep_tuples:
        L = len(ep)
        pv = ep["pwr_valid"].to_numpy(np.float32)
        x14 = ep[list(POWER_FEATS)].to_numpy(np.float32) * pv[:, None]
        xeng = np.column_stack([
            np.clip(np.nan_to_num(((ep[c].to_numpy(np.float32) - eng_stats[c][0]) / eng_stats[c][1]) * pv, 0.0), -8.0, 8.0)
            for c in POWER64_ENG_COLS
        ]).astype(np.float32)

        flat_14.append(x14)
        flat_eng.append(xeng)
        flat_seq.append(seq_m.astype(np.float32))
        flat_raw.append(raw_m.astype(np.float32))

        if L >= T_WIN:
            blk = ep["blocked"].to_numpy()[T_WIN - 1 :]
            y = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)[T_WIN - 1 :]
            keep = (blk == 0) & ~np.isnan(y).all(axis=1)
            if keep.any():
                local_ends = np.flatnonzero(keep) + (T_WIN - 1)
                end_idx.append((offset + local_ends).astype(np.int64))
                y_list.append(y[keep].astype(np.float32))
                sid_list.append(np.full(int(keep.sum()), int(ep["scenario_id"].iloc[0]), dtype=np.int32))
        offset += L

    return {
        "flat_14": np.concatenate(flat_14, axis=0),
        "flat_eng": np.concatenate(flat_eng, axis=0),
        "flat_seq64": np.concatenate(flat_seq, axis=0),
        "flat_raw64": np.concatenate(flat_raw, axis=0),
        "end_idx": np.concatenate(end_idx, axis=0),
        "y": np.concatenate(y_list, axis=0),
        "sid": np.concatenate(sid_list, axis=0),
    }, eng_stats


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
    out["mean_roc_auc"] = round(float(np.mean([out[hc]["roc_auc"] for hc in REAL_HORIZON_COLS])), 4)
    return out


class TabularPowerNet(torch.nn.Module):
    def __init__(self, d_in: int, head_name: str = "gru", d: int = 48):
        super().__init__()
        self.proj = torch.nn.Sequential(torch.nn.Linear(d_in, d), torch.nn.GELU(), torch.nn.LayerNorm(d))
        self.head = (GRUHead if head_name == "gru" else TCNHead)(d, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.proj(x))


def _stage_gpu_dataset(d: dict, device: str) -> dict:
    return {
        "flat_14": torch.as_tensor(d["flat_14"], dtype=torch.float32, device=device),
        "flat_eng": torch.as_tensor(d["flat_eng"], dtype=torch.float32, device=device),
        "flat_seq64": torch.as_tensor(d["flat_seq64"], dtype=torch.float32, device=device),
        "flat_raw64": torch.as_tensor(d["flat_raw64"], dtype=torch.float32, device=device),
        "end_idx": torch.as_tensor(d["end_idx"], dtype=torch.long, device=device),
        "y": torch.as_tensor(d["y"], dtype=torch.float32, device=device),
    }


def _run_power_model(name: str, mode: str, ctor_fn, tr_d: dict, tr_g: dict, va_d: dict, va_g: dict, te_d: dict, te_g: dict, epochs: int = 8, batch_size: int = 1024, seed: int = 0, device: str = "cuda") -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    model = ctor_fn().to(device)
    y_tr = tr_d["y"]
    pw = []
    for h in range(3):
        m = ~np.isnan(y_tr[:, h]); pos = max(float(y_tr[m, h].sum()), 1.0)
        pw.append(float(np.clip((m.sum() - pos) / pos, 1.0, 20.0)))
    pos_w = torch.tensor(pw, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    offs = torch.arange(-(T_WIN - 1), 1, dtype=torch.long, device=device)

    def _gather(g: dict, idx_t: torch.Tensor):
        win_idx = g["end_idx"][idx_t].unsqueeze(1) + offs.unsqueeze(0)  # (B, T)
        if mode == "tab14":
            return (g["flat_14"][win_idx],)
        if mode == "eng17":
            return (g["flat_eng"][win_idx],)
        if mode == "seq64":
            return (g["flat_seq64"][win_idx], None)
        if mode == "raw64":
            return (g["flat_raw64"][win_idx], None)
        if mode == "hybrid64":
            return (g["flat_seq64"][win_idx], g["flat_eng"][win_idx])
        raise ValueError(mode)

    def _predict_all(g: dict, n: int) -> np.ndarray:
        model.eval()
        zs = []
        with torch.no_grad():
            for i in range(0, n, 1024):
                idx_t = torch.arange(i, min(i + 1024, n), dtype=torch.long, device=device)
                zs.append(model(*_gather(g, idx_t)).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    best_ap, best_st, bad = -1.0, None, 0
    rng = np.random.default_rng(seed)
    n_tr, n_va, n_te = len(tr_d["y"]), len(va_d["y"]), len(te_d["y"])

    for _ in range(epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(n_tr), dtype=torch.long, device=device)
        for i in range(0, n_tr, batch_size):
            idx_t = perm[i : i + batch_size]
            inp = _gather(tr_g, idx_t)
            yb = tr_g["y"][idx_t]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = masked_bce_with_options(model(*inp), yb, pos_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        sched.step()

        zv = _predict_all(va_g, n_va)
        pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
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
    zv = _predict_all(va_g, n_va)
    cal = _fit_platt_3h(zv, va_d["y"])
    pv_cal = _apply_platt(zv, cal)
    thrs = []
    for h in range(3):
        mv = ~np.isnan(va_d["y"][:, h]); yyv, ppv = va_d["y"][mv, h].astype(int), pv_cal[mv, h]
        bf, bt = -1.0, 0.5
        for t in np.linspace(0.10, 0.85, 16):
            _, _, f1, _ = precision_recall_fscore_support(yyv, (ppv >= t).astype(int), average="binary", zero_division=0)
            if f1 > bf:
                bf, bt = float(f1), float(t)
        thrs.append(bt)

    val_met = _eval_3h(va_d["y"], pv_cal, thrs)
    zte = _predict_all(te_g, n_te)
    pte_cal = _apply_platt(zte, cal)
    te_met = _eval_3h(te_d["y"], pte_cal, thrs)

    per_scen = {}
    for sid in np.unique(te_d["sid"]):
        m = te_d["sid"] == sid
        per_scen[f"s{int(sid)}"] = _eval_3h(te_d["y"][m], pte_cal[m], thrs)

    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO()
    torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    return {
        "name": name, "mode": mode, "val_y1_pr_auc": val_met["y_1"]["pr_auc"],
        "val_mean_pr_auc": val_met["mean_pr_auc"],
        "val_metrics": val_met, "test_metrics": te_met, "per_scenario_test": per_scen,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _eval_gps_ablation(device: str) -> list[dict]:
    tr_v2 = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_v2 = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_v2 = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")
    tr_11 = pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl")
    va_11 = pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl")
    te_11 = pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl")

    def _zero_gps(eps):
        out = []
        for ep in eps:
            g = ep.copy()
            for c in GPS_FEATS:
                g[c] = 0.0
            g["gps_ok"] = 0.0
            out.append(g)
        return out

    results = []
    configs = [
        ("mm6_with_gps", tr_v2, va_v2, te_v2, MOD_V2, "gated", "tcn", 12, 256),
        ("mm6_gps_zeroed", _zero_gps(tr_v2), _zero_gps(va_v2), _zero_gps(te_v2), MOD_V2, "gated", "tcn", 12, 256),
        ("mm6_drop_gps", tr_v2, va_v2, te_v2, {k: v for k, v in MOD_V2.items() if k != "gps"}, "gated", "tcn", 12, 256),
        ("all11_with_gps", tr_11, va_11, te_11, MOD_ALL11, "gated", "tcn", 8, 512),
        ("all11_drop_gps", tr_11, va_11, te_11, {k: v for k, v in MOD_ALL11.items() if k != "gps"}, "gated", "tcn", 8, 512),
    ]
    for name, tr_e, va_e, te_e, md, fus, hd, ep_n, bs in configs:
        _set_seed(0)
        tr_d = build_arrays(tr_e, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        va_d = build_arrays(va_e, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_d = build_arrays(te_e, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        mdl = FusionTemporalModel({m: len(c) for m, c in md.items()}, fusion=fus, head=hd, d=48, n_horizons=3)
        cfg = TrainConfig(epochs=ep_n, batch_size=bs, lr=1.8e-3, weight_decay=1e-4, patience=3, modality_dropout=0.25, seed=0, use_amp=(device == "cuda"), use_scheduler=True)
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
        val_met = _eval_3h(va_d["y"], pv, thrs)
        pte = predict_proba(mdl, te_d, device=device, batch_size=512)
        te_met = _eval_3h(te_d["y"], pte, thrs)
        per_scen = {}
        te_sc_map = {}
        for e in te_e:
            te_sc_map.setdefault(int(e["scenario_id"].iloc[0]), []).append(e)
        for sid, eps in te_sc_map.items():
            sd = build_arrays(eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
            per_scen[f"s{sid}"] = _eval_3h(sd["y"], predict_proba(mdl, sd, device=device, batch_size=512), thrs)
        results.append({"name": name, "val_mean_pr_auc": val_met["mean_pr_auc"], "val_y1_pr_auc": val_met["y_1"]["pr_auc"], "test_metrics": te_met, "per_scenario_test": per_scen})
        sc_txt = ", ".join(f"{k}={v['y_1']['pr_auc']:.4f}" for k, v in per_scen.items())
        print(f"  [GPS {name:16s}] Val_y1={val_met['y_1']['pr_auc']:.4f} Test_y1={te_met['y_1']['pr_auc']:.4f} ({sc_txt})", flush=True)
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p64_maps = _load_p64_maps((17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29))

    results = {}
    partial_p = OUT_DIR / "exp3_4a_partial.json"
    if partial_p.exists():
        loaded = json.loads(partial_p.read_text())
        if "mm6" in loaded and len(loaded["mm6"]) == 8:
            results["mm6"] = loaded["mm6"]
            print(f"Loaded {len(results['mm6'])} completed MM6 64-beam results from exp3_4a_partial.json", flush=True)

    for split_tag, split_dir, ep_n, bs in (("mm6", SPLIT_V2, 10, 512), ("all11", SPLIT_ALL11, 8, 1024)):
        if split_tag in results:
            continue
        print(f"\n=== EXPERIMENT 3 ({split_tag.upper()}): 64-BEAM POWER & RELATIVE ATTENUATION ===", flush=True)
        tr_d, eng_stats = _prepare_split_indexed(pd.read_pickle(split_dir / "train_episodes.pkl"), p64_maps)
        va_d, _ = _prepare_split_indexed(pd.read_pickle(split_dir / "val_episodes.pkl"), p64_maps, eng_stats)
        te_d, _ = _prepare_split_indexed(pd.read_pickle(split_dir / "test_episodes.pkl"), p64_maps, eng_stats)

        tr_g = _stage_gpu_dataset(tr_d, device)
        va_g = _stage_gpu_dataset(va_d, device)
        te_g = _stage_gpu_dataset(te_d, device)

        specs = [
            (f"{split_tag}_pwr14_gru", "tab14", lambda: TabularPowerNet(len(POWER_FEATS), "gru", 48)),
            (f"{split_tag}_pwr64_eng17_gru", "eng17", lambda: TabularPowerNet(len(POWER64_ENG_COLS), "gru", 48)),
            (f"{split_tag}_pwr64_eng17_tcn", "eng17", lambda: TabularPowerNet(len(POWER64_ENG_COLS), "tcn", 48)),
            (f"{split_tag}_pwr64_raw_cnn_gru", "raw64", lambda: Power64HybridPredictor("cnn", "gru", in_beam_ch=2, eng_dim=0, d=48)),
            (f"{split_tag}_pwr64_cnn_gru", "seq64", lambda: Power64HybridPredictor("cnn", "gru", in_beam_ch=3, eng_dim=0, d=48)),
            (f"{split_tag}_pwr64_cnn_tcn", "seq64", lambda: Power64HybridPredictor("cnn", "tcn", in_beam_ch=3, eng_dim=0, d=48)),
            (f"{split_tag}_pwr64_beam_attn", "seq64", lambda: Power64HybridPredictor("attn", "gru", in_beam_ch=3, eng_dim=0, d=48)),
            (f"{split_tag}_pwr64_hybrid_tcn", "hybrid64", lambda: Power64HybridPredictor("cnn", "tcn", in_beam_ch=3, eng_dim=len(POWER64_ENG_COLS), d=48)),
        ]
        res_split = []
        for name, mode, ctor in specs:
            r = _run_power_model(name, mode, ctor, tr_d, tr_g, va_d, va_g, te_d, te_g, epochs=ep_n, batch_size=bs, seed=0, device=device)
            res_split.append(r)
            sc_str = ", ".join(f"{k}={v['y_1']['pr_auc']:.4f}" for k, v in r["per_scenario_test"].items())
            print(f"  [{name:28s}] Val_y1={r['val_y1_pr_auc']:.4f} | Test_y1={r['test_metrics']['y_1']['pr_auc']:.4f} ({sc_str}) ECE={r['test_metrics']['y_1']['ece']:.4f} [{r['elapsed_s']}s]", flush=True)
            atomic_write_json({**results, split_tag: res_split}, partial_p)
        results[split_tag] = res_split
        del tr_g, va_g, te_g, tr_d, va_d, te_d
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\n=== EXPERIMENT 4A: STATIC GPS SHORTCUT AUDIT ===", flush=True)
    results["exp4a_gps_ablation"] = _eval_gps_ablation(device)

    atomic_write_json(results, OUT_DIR / "exp3_4a_summary.json")
    print(f"Saved {OUT_DIR / 'exp3_4a_summary.json'}")


if __name__ == "__main__":
    main()
