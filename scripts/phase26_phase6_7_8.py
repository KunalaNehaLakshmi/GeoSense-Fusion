"""Phase 26 Phases 6, 7 & 8: Power-64 Noise/Denoising, 2D-LiDAR Temporal+Cam Fusion, 12-Scenario Matrix & LOSO CV.

Strictly preserves locked holdout scenarios [18, 29] untouched for final Phase 12 evaluation unless
comparing apples-to-apples against Phase 25's official ALL11 Power-64 benchmark (`val=[20, 28]`).
"""
from __future__ import annotations

import argparse
import csv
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.los_geometry import (
    LOS_FRAME_COLS,
    OBJ_FEAT_COLS,
    build_track_aligned_windows,
    extract_episode_los_tracks,
    load_link_corridors,
)
from geosense.data.phase24_features import compute_episode_dt_s
from geosense.data.phase25_features import POWER64_P25_COLS, compute_causal_power64_p25
from geosense.data.phase26_power_lidar import (
    LIDAR_TEMP_EXTRA_COLS,
    POWER64_P26_COLS,
    compute_causal_lidar_temporal_features,
    compute_causal_power64_p26,
    load_lidar2d_cache_map,
)
from geosense.data.real_features import LIDAR_FEATS, REAL_HORIZON_COLS
from geosense.decision.handoff import HandoffConfig
from geosense.evaluation.blockage_metrics import (
    block_bootstrap_ci,
    classification_summary,
    event_level_handoff_summary,
    paired_block_bootstrap_diff,
    recall_at_fa_per_min,
    recall_by_lead_time,
    tune_threshold_val,
)
from geosense.experiments.ledger import append_ledger_row
from geosense.models.phase24_models import Power64HybridPredictor, masked_bce_with_options
from geosense.models.phase25_models import BEVCorridorCNNPredictor
from geosense.models.trajectory_models import GeomAwareTrajectoryTCN

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
RAW = ROOT / "data/raw"
P64_CACHE = ROOT / "results/real_data/phase24/power64_cache"
L2D_CACHE = ROOT / "data/features/real_data/lidar2d_cache"
OBJ_CACHE = ROOT / "results/real_data/phase26/object_cache"
OUT_DIR = ROOT / "results/real_data/phase26/phase6_7_8"
LEDGER = ROOT / "results/experiment_ledger.csv"


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _platt_fit_apply(z_val: np.ndarray, y_val: np.ndarray, z_eval_list: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray], list[float], list[float]]:
    a_l, b_l = [], []
    p_val = np.zeros_like(z_val, dtype=np.float32)
    p_evals = [np.zeros_like(z, dtype=np.float32) for z in z_eval_list]
    for h in range(3):
        m = ~np.isnan(y_val[:, h])
        yh = y_val[m, h].astype(int)
        zh = z_val[m, h].reshape(-1, 1)
        if len(np.unique(yh)) >= 2:
            lr = LogisticRegression(C=1.0, max_iter=300).fit(zh, yh)
            a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        else:
            a, b = 1.0, 0.0
        a_l.append(a); b_l.append(b)
        p_val[:, h] = 1.0 / (1.0 + np.exp(-np.clip(z_val[:, h] * a + b, -40.0, 40.0)))
        for ei, z_ev in enumerate(z_eval_list):
            p_evals[ei][:, h] = 1.0 / (1.0 + np.exp(-np.clip(z_ev[:, h] * a + b, -40.0, 40.0)))
    return p_val, p_evals, a_l, b_l


def _eval_split(y: np.ndarray, p: np.ndarray, ep_meta: list[tuple[pd.DataFrame, np.ndarray]], thrs: list[float], do_boot: bool = True) -> dict:
    out = {}
    ep_ids = np.empty(len(y), dtype=object)
    ep_ids[:] = ""
    pos = 0
    ep_tuples_lt = []
    ep_tuples_ho = []
    for ep_df, widx in ep_meta:
        k = len(widx)
        probs_ep = np.zeros(len(ep_df), dtype=np.float32)
        mask_ep = np.zeros(len(ep_df), dtype=bool)
        blk_ep = (ep_df["blocked"].to_numpy(int) == 1)
        if k > 0:
            ep_ids[pos : pos + k] = str(ep_df["episode_id"].iloc[0])
            probs_ep[widx] = p[pos : pos + k, 1]
            probs_ep[blk_ep] = 0.0
            mask_ep[widx] = True
            pos += k
        t_ep = ep_df["t_sec"].to_numpy(np.float64)
        ep_tuples_lt.append((t_ep, blk_ep, probs_ep, mask_ep))
        ep_tuples_ho.append((t_ep, probs_ep, blk_ep))
    for h_i, hc in enumerate(REAL_HORIZON_COLS):
        m = ~np.isnan(y[:, h_i])
        out[hc] = classification_summary(y[m, h_i], p[m, h_i], threshold=thrs[h_i])
        if do_boot and hc == "y_1":
            out[hc]["pr_auc_ci95"] = block_bootstrap_ci(y[m, h_i], p[m, h_i], episode_ids=ep_ids[m], n_boot=300, seed=42)
    cfg = HandoffConfig(risk_threshold=float(thrs[1]))
    out["lead_time"] = recall_by_lead_time(ep_tuples_lt, threshold=float(thrs[1]))
    out["fa_targets"] = recall_at_fa_per_min(y[:, 1], p[:, 1], ep_tuples_ho, cfg=cfg)
    out["handoff"] = event_level_handoff_summary(ep_tuples_ho, cfg=cfg)
    return out


# =====================================================================
# PHASE 6: POWER-64 EMPIRICAL NOISE & CAUSAL DENOISING / BEAM PHYSICS
# =====================================================================
def _load_p64_maps(sids: tuple[int, ...]) -> dict[int, tuple[dict[int, int], np.ndarray]]:
    p64_maps = {}
    for sid in sids:
        z = np.load(P64_CACHE / f"s{sid}_pwr64.npz")
        sidx = z["sample_index"].astype(np.int64)
        p64_maps[sid] = ({int(s): i for i, s in enumerate(sidx)}, z["pwr64"])
    return p64_maps


def _analyze_p64_noise(sids: tuple[int, ...] = (17, 19, 20, 25, 26, 28)) -> dict:
    """Empirical RX power jitter, single-frame spikes & pre-onset diffraction analysis on Dev scenarios."""
    p64_maps = _load_p64_maps(sids)
    jitter_all, mad_all, spike_frac, switch_nonblk, switch_pre = [], [], [], [], []
    asym_nonblk, asym_pre, atten_nonblk, atten_pre = [], [], [], []
    per_scen = {}
    for sid in sids:
        eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        idx_map, mat = p64_maps[sid]
        j_s, sp_s = [], []
        for ep in eps:
            rows = [idx_map[int(s)] for s in ep["sample_index"].to_numpy(np.int64)]
            dt = compute_episode_dt_s(ep["t_sec"].to_numpy(np.float64))
            pv = ep["pwr_valid"].to_numpy(np.float32)
            p_sub = np.maximum(np.nan_to_num(mat[rows], nan=0.0), 1e-6)
            pmax = p_sub.max(axis=1)
            logp = np.log(pmax)
            d1 = np.diff(logp)
            blk = (ep["blocked"].to_numpy(int) == 1)
            t = ep["t_sec"].to_numpy(np.float64)
            onsets = np.where(blk[1:] & (~blk[:-1]))[0] + 1
            nonblk_mask = ~blk
            for oi in onsets:
                nonblk_mask[(t >= t[oi] - 2.0) & (t <= t[oi] + 1.0)] = False
            nb_d1 = d1[nonblk_mask[1:] & nonblk_mask[:-1] & (pv[1:] > 0.5)]
            if len(nb_d1) > 10:
                mad = float(np.median(np.abs(nb_d1 - np.median(nb_d1))))
                rms = float(np.sqrt(np.mean(nb_d1 ** 2)))
                j_s.append(rms)
                jitter_all.append(rms); mad_all.append(mad)
                sp_s.append(float(np.mean(np.abs(nb_d1) > max(3.0 * mad, 0.15))))
                spike_frac.append(sp_s[-1])

            eng26, _ = compute_causal_power64_p26(mat[rows], dt, pv)
            b_star = np.argmax(p_sub, axis=1)
            sw = (b_star[1:] != b_star[:-1]).astype(np.float32)
            if nonblk_mask[1:].any():
                switch_nonblk.append(float(sw[nonblk_mask[1:]].mean()))
            asym = eng26["p64_nbr_asym"].to_numpy(np.float64)
            atten = eng26["p64_smooth_rel_atten"].to_numpy(np.float64)
            asym_nonblk.append(float(np.mean(np.abs(asym[nonblk_mask])))) if nonblk_mask.any() else None
            atten_nonblk.append(float(np.mean(atten[nonblk_mask]))) if nonblk_mask.any() else None
            pre_mask = np.zeros(len(t), dtype=bool)
            for oi in onsets:
                pre_mask |= (t >= t[oi] - 1.5) & (t < t[oi])
            if pre_mask[1:].any():
                switch_pre.append(float(sw[pre_mask[1:]].mean()))
                asym_pre.append(float(np.mean(np.abs(asym[pre_mask]))))
                atten_pre.append(float(np.mean(atten[pre_mask])))
        per_scen[f"s{sid}"] = {
            "nonblk_d1_log_rms": round(float(np.mean(j_s)) if j_s else 0.0, 5),
            "spike_rate_gt3mad": round(float(np.mean(sp_s)) if sp_s else 0.0, 5),
        }
    return {
        "scenarios": list(sids),
        "mean_nonblk_d1_log_rms": round(float(np.mean(jitter_all)), 5),
        "mean_nonblk_d1_mad": round(float(np.mean(mad_all)), 5),
        "mean_spike_rate_gt3mad": round(float(np.mean(spike_frac)), 5),
        "beam_switch_rate_nonblk": round(float(np.mean(switch_nonblk)), 5),
        "beam_switch_rate_pre15s": round(float(np.mean(switch_pre)), 5),
        "abs_nbr_asym_nonblk": round(float(np.mean(asym_nonblk)), 5),
        "abs_nbr_asym_pre15s": round(float(np.mean(asym_pre)), 5),
        "smooth_rel_atten_nonblk": round(float(np.mean(atten_nonblk)), 5),
        "smooth_rel_atten_pre15s": round(float(np.mean(atten_pre)), 5),
        "per_scenario": per_scen,
    }


def _build_p64_split(episodes: list[pd.DataFrame], p64_maps: dict, mode: str, stats: dict | None = None, T: int = 10):
    cols = POWER64_P25_COLS if mode == "p25" else POWER64_P26_COLS
    fn = compute_causal_power64_p25 if mode == "p25" else compute_causal_power64_p26
    ep_data = []
    for ep in episodes:
        sid = int(ep["scenario_id"].iloc[0])
        idx_map, mat = p64_maps[sid]
        rows = [idx_map[int(s)] for s in ep["sample_index"].to_numpy(np.int64)]
        dt = compute_episode_dt_s(ep["t_sec"].to_numpy(np.float64))
        pv = ep["pwr_valid"].to_numpy(np.float32)
        eng_df, seq = fn(mat[rows], dt, pv)
        ep_data.append((ep, eng_df, (seq * pv[:, None, None]).astype(np.float16)))
    if stats is None:
        df_all = pd.concat([d for _, d, _ in ep_data], ignore_index=True)
        pv_all = np.concatenate([ep["pwr_valid"].to_numpy(np.float32) > 0.5 for ep, _, _ in ep_data])
        stats = {}
        for c in cols:
            v = df_all.loc[pv_all, c].to_numpy(np.float64)
            v = v[np.isfinite(v)]
            mu = float(v.mean()) if len(v) else 0.0
            sd = float(v.std()) if len(v) else 1.0
            stats[c] = (mu, sd if sd > 1e-6 else 1.0)
    f_eng, f_seq, end_idx, ys, ep_meta = [], [], [], [], []
    off = 0
    for ep, eng_df, seq_m in ep_data:
        L = len(ep)
        pv = ep["pwr_valid"].to_numpy(np.float32)
        xeng = np.column_stack([
            np.clip(np.nan_to_num(((eng_df[c].to_numpy(np.float32) - stats[c][0]) / stats[c][1]) * pv, 0.0), -8.0, 8.0)
            for c in cols
        ]).astype(np.float32)
        f_eng.append(xeng)
        f_seq.append(seq_m)
        if L >= T:
            blk = ep["blocked"].to_numpy(int)
            y_ep = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
            w_end = np.arange(T - 1, L)
            valid = (blk[w_end] == 0) & (~np.isnan(y_ep[w_end]).all(axis=1))
            if valid.any():
                vi = w_end[valid]
                end_idx.append(off + vi)
                ys.append(y_ep[vi])
                ep_meta.append((ep, vi))
            else:
                ep_meta.append((ep, np.empty(0, dtype=np.int64)))
        else:
            ep_meta.append((ep, np.empty(0, dtype=np.int64)))
        off += L
    return {
        "f_eng": np.concatenate(f_eng, axis=0),
        "f_seq": np.concatenate(f_seq, axis=0),
        "end_idx": np.concatenate(end_idx, axis=0),
        "y": np.concatenate(ys, axis=0),
        "ep_meta": ep_meta,
        "stats": stats,
        "cols": cols,
    }


def _train_p64_variant(name: str, mode: str, tr_d: dict, va_d: dict, te_d: dict | None, seed: int, device: str, T: int = 10, epochs: int = 10, batch_size: int = 256) -> dict:
    _set_seed(seed)
    rng = np.random.default_rng(seed)
    in_ch = 5 if mode == "p25" else 7
    eng_dim = len(tr_d["cols"])
    mdl = Power64HybridPredictor(spatial_kind="cnn", head_name="tcn", in_beam_ch=in_ch, eng_dim=eng_dim, d=48, n_out=3, dropout=0.20).to(device)
    y_tr = tr_d["y"]
    pos_w = torch.tensor([
        min(float((np.nansum(y_tr[:, h] == 0) + 1.0) / max(float(np.nansum(y_tr[:, h] == 1)), 1.0)), 12.0)
        for h in range(3)
    ], dtype=torch.float32, device=device)

    pos_idx = np.where(np.nan_to_num(y_tr[:, 1], nan=0.0) > 0.5)[0]
    neg_idx = np.where(~(np.nan_to_num(y_tr[:, 1], nan=0.0) > 0.5))[0]
    # Neg cap = 4x positives per epoch for tractable runtime on 600k ALL11 windows while preserving pos distribution
    n_neg_ep = min(len(neg_idx), max(len(pos_idx) * 4, 20000))

    f_eng_tr = torch.from_numpy(tr_d["f_eng"]).to(device)
    f_seq_tr = torch.from_numpy(tr_d["f_seq"]).to(device)
    e_tr = tr_d["end_idx"]
    rel = np.arange(-T + 1, 1, dtype=np.int64)[None, :]

    def _pred(d: dict) -> np.ndarray:
        fe = torch.from_numpy(d["f_eng"]).to(device)
        fs = torch.from_numpy(d["f_seq"]).to(device)
        ei = d["end_idx"]
        zs = []
        mdl.eval()
        with torch.no_grad():
            for i in range(0, len(ei), 512):
                gidx = torch.from_numpy(ei[i : i + 512][:, None] + rel).to(device)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(fs[gidx].float(), fe[gidx]).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    opt = torch.optim.AdamW(mdl.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val, best_st = -1.0, None
    t0 = time.perf_counter()
    for _ in range(epochs):
        mdl.train()
        chosen_neg = rng.choice(neg_idx, size=n_neg_ep, replace=False)
        order = np.concatenate([pos_idx, chosen_neg])
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            b = order[i : i + batch_size]
            gidx = torch.from_numpy(e_tr[b][:, None] + rel).to(device)
            yb = torch.from_numpy(y_tr[b]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                logits = mdl(f_seq_tr[gidx].float(), f_eng_tr[gidx])
                loss = masked_bce_with_options(logits, yb, pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        sch.step()
        zv = _pred(va_d)
        m1 = ~np.isnan(va_d["y"][:, 1])
        pv1 = 1.0 / (1.0 + np.exp(-np.clip(zv[m1, 1], -40.0, 40.0)))
        vp = classification_summary(va_d["y"][m1, 1], pv1)["pr_auc"]
        if vp > best_val:
            best_val = vp
            best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}

    mdl.load_state_dict(best_st); mdl.eval()
    zv = _pred(va_d)
    eval_zs = [_pred(te_d)] if te_d is not None else []
    p_val, p_evals, a_l, b_l = _platt_fit_apply(zv, va_d["y"], eval_zs)
    thrs = [tune_threshold_val(va_d["y"][~np.isnan(va_d["y"][:, h]), h], p_val[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]
    val_m = _eval_split(va_d["y"], p_val, va_d["ep_meta"], thrs, do_boot=True)
    test_m = _eval_split(te_d["y"], p_evals[0], te_d["ep_meta"], thrs, do_boot=True) if te_d is not None else None

    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO()
    torch.save({"best_model": best_st, "cal": {"a": a_l, "b": b_l}, "thrs": thrs, "mode": mode, "stats": tr_d["stats"], "cols": tr_d["cols"]}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)
    del f_eng_tr, f_seq_tr, mdl
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    res = {
        "name": name, "seed": seed, "mode": mode, "val": val_m, "test": test_m,
        "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ckpt_p),
        "thrs": thrs, "elapsed_s": round(time.perf_counter() - t0, 2),
        "_p_val": p_val, "_p_test": p_evals[0] if p_evals else None,
    }
    return res


def run_phase6(device: str) -> dict:
    print("\n=== PHASE 6: POWER-64 EMPIRICAL NOISE & CAUSAL DENOISING / BEAM PHYSICS ===", flush=True)
    noise_stats = _analyze_p64_noise((17, 19, 20, 25, 26, 28))
    atomic_write_json(noise_stats, OUT_DIR / "power64_noise_analysis.json")
    print(f"  [Noise] rms={noise_stats['mean_nonblk_d1_log_rms']}, spike_rate={noise_stats['mean_spike_rate_gt3mad']}, "
          f"switch nonblk={noise_stats['beam_switch_rate_nonblk']} -> pre1.5s={noise_stats['beam_switch_rate_pre15s']}, "
          f"smooth_rel_atten nonblk={noise_stats['smooth_rel_atten_nonblk']} -> pre1.5s={noise_stats['smooth_rel_atten_pre15s']}", flush=True)

    p64_maps = _load_p64_maps((17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29))
    tr_all = [ep for s in (17, 18, 19, 25, 26, 29) for ep in pd.read_pickle(PROC / f"scenario{s}_episodes.pkl")]
    va_all = [ep for s in (20, 28) for ep in pd.read_pickle(PROC / f"scenario{s}_episodes.pkl")]
    te_all = [ep for s in (21, 24, 27) for ep in pd.read_pickle(PROC / f"scenario{s}_episodes.pkl")]

    runs_comp = {}
    for mode in ("p25", "p26"):
        tr_d = _build_p64_split(tr_all, p64_maps, mode)
        va_d = _build_p64_split(va_all, p64_maps, mode, tr_d["stats"])
        te_d = _build_p64_split(te_all, p64_maps, mode, tr_d["stats"])
        name = f"all11_{mode}_hybrid_tcn"
        s_runs = []
        for sd in (0, 1, 2):
            r = _train_p64_variant(name, mode, tr_d, va_d, te_d, sd, device)
            s_runs.append(r)
            print(f"  [{name} s{sd}] Val y1={r['val']['y_1']['pr_auc']:.4f} | Test y1={r['test']['y_1']['pr_auc']:.4f}, y2={r['test']['y_2']['pr_auc']:.4f}, ECE={r['test']['y_1']['ece']:.4f} [{r['elapsed_s']}s]", flush=True)
        runs_comp[mode] = (s_runs, va_d, te_d)

    # Paired Val & Test bootstrap comparison (seed 0 + 3-seed ensemble mean)
    pv_a = np.mean([r["_p_val"][:, 1] for r in runs_comp["p25"][0]], axis=0)
    pv_b = np.mean([r["_p_val"][:, 1] for r in runs_comp["p26"][0]], axis=0)
    pt_a = np.mean([r["_p_test"][:, 1] for r in runs_comp["p25"][0]], axis=0)
    pt_b = np.mean([r["_p_test"][:, 1] for r in runs_comp["p26"][0]], axis=0)
    va_d, te_d = runs_comp["p25"][1], runs_comp["p25"][2]
    mva = ~np.isnan(va_d["y"][:, 1]); mte = ~np.isnan(te_d["y"][:, 1])
    diff_val = paired_block_bootstrap_diff(va_d["y"][mva, 1], pv_a[mva], pv_b[mva], n_boot=400, seed=42)
    diff_test = paired_block_bootstrap_diff(te_d["y"][mte, 1], pt_a[mte], pt_b[mte], n_boot=400, seed=42)

    # Also train zero-leakage Dev-Only Power64 excluding [18, 29] so Phase 12 can evaluate cleanly on locked holdout [18, 29]!
    tr_dev = [ep for s in (17, 19, 25, 26) for ep in pd.read_pickle(PROC / f"scenario{s}_episodes.pkl")]
    best_mode = "p26" if np.mean([r["val"]["y_1"]["pr_auc"] for r in runs_comp["p26"][0]]) >= np.mean([r["val"]["y_1"]["pr_auc"] for r in runs_comp["p25"][0]]) else "p25"
    tr_dd = _build_p64_split(tr_dev, p64_maps, best_mode)
    va_dd = _build_p64_split(va_all, p64_maps, best_mode, tr_dd["stats"])
    devonly = _train_p64_variant(f"dev_no18_29_{best_mode}_hybrid_tcn", best_mode, tr_dd, va_dd, None, 0, device)
    devonly.pop("_p_val", None); devonly.pop("_p_test", None)

    def _clean(r_list):
        out = []
        for r in r_list:
            c = dict(r); c.pop("_p_val", None); c.pop("_p_test", None)
            out.append(c)
        return out

    summary = {
        "noise_analysis": noise_stats,
        "p25_runs": _clean(runs_comp["p25"][0]),
        "p26_runs": _clean(runs_comp["p26"][0]),
        "paired_val_p26_minus_p25": diff_val,
        "paired_test_p26_minus_p25": diff_test,
        "dev_no18_29_ckpt": devonly,
    }
    for m_key in ("p25", "p26"):
        rs = runs_comp[m_key][0]
        v_mean = float(np.mean([r["val"]["y_1"]["pr_auc"] for r in rs]))
        t_mean = float(np.mean([r["test"]["y_1"]["pr_auc"] for r in rs]))
        append_ledger_row(LEDGER, exp_id=f"p26_ph6_{m_key}", config={"mode": m_key}, seed=999, split="val+test", metrics={"val_y1_mean": round(v_mean, 4), "test_y1_mean": round(t_mean, 4)}, notes="Phase 6 ALL11 Power-64 3-seed mean", repo_root=ROOT)
    atomic_write_json(summary, OUT_DIR / "phase6_power_results.json")
    return summary


# =====================================================================
# PHASE 7: 2D-LIDAR TEMPORAL BEV & IMAGE-SPACE LOS+LIDAR+POWER FUSION
# =====================================================================
class CamLidarPowerFusionNet(torch.nn.Module):
    """Residual missing-modality-safe fusion: Camera Trajectory/LOS + 2D-LiDAR BEV + Power64 scalar/delta."""

    def __init__(self, cam_dim: int, lid_tab_dim: int, pwr_dim: int, d: int = 64, n_out: int = 3, dropout: float = 0.2):
        super().__init__()
        self.cam_proj = torch.nn.Sequential(torch.nn.Linear(cam_dim, d), torch.nn.LayerNorm(d), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.lid_bev = BEVCorridorCNNPredictor(out=d, n_out=n_out, head_kind="gru", res_blocks=True, dropout=dropout)
        # Extract sequence embeddings before head via helper forward
        self.lid_tab = torch.nn.Sequential(torch.nn.Linear(lid_tab_dim, d // 2), torch.nn.LayerNorm(d // 2), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.pwr_proj = torch.nn.Sequential(torch.nn.Linear(pwr_dim, d // 2), torch.nn.LayerNorm(d // 2), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.gate_l = torch.nn.Linear(d + d + d // 2, 1)
        self.gate_p = torch.nn.Linear(d + d // 2, 1)
        self.temporal = GeomAwareTrajectoryTCN(d + d // 2, d=d, n_out=n_out, dropout=dropout) if False else None
        self.head = torch.nn.GRU(d, d, batch_first=True)
        self.res_l = torch.nn.Linear(d + d // 2, d)
        self.res_p = torch.nn.Linear(d // 2, d)
        self.norm = torch.nn.LayerNorm(d)
        self.cls = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(d, n_out))

    def forward(self, x_cam: torch.Tensor, x_bev: torch.Tensor, x_ltab: torch.Tensor, lid_av: torch.Tensor, x_pwr: torch.Tensor, pwr_av: torch.Tensor) -> torch.Tensor:
        B, T = x_cam.shape[:2]
        hc = self.cam_proj(x_cam)
        delta = torch.zeros_like(x_bev[:, :, 1:2])
        if T > 1:
            delta[:, 1:] = torch.abs(x_bev[:, 1:, 1:2] - x_bev[:, :-1, 1:2])
        corr = self.lid_bev.corridor_map.expand(B, T, 1, 32, 32)
        hl_bev = self.lid_bev.net(torch.cat([x_bev, delta, corr], dim=2).reshape(B * T, 4, 32, 32)).reshape(B, T, -1)
        hl_comb = torch.cat([hl_bev, self.lid_tab(x_ltab)], dim=-1)
        gl = torch.sigmoid(self.gate_l(torch.cat([hc, hl_comb], dim=-1))) * lid_av.unsqueeze(-1)
        hp = self.pwr_proj(x_pwr)
        gp = torch.sigmoid(self.gate_p(torch.cat([hc, hp], dim=-1))) * pwr_av.unsqueeze(-1)
        h = self.norm(hc + gl * torch.tanh(self.res_l(hl_comb)) + gp * torch.tanh(self.res_p(hp)))
        out, _ = self.head(h)
        return self.cls(out[:, -1])


def _load_lidar_split(sids: list[int], tstats: dict | None = None, T: int = 10):
    bevs, tabs, end_idx, ys, ep_meta = [], [], [], [], []
    raw_tabs = []
    ep_bundles = []
    cols = list(LIDAR_FEATS) + list(LIDAR_TEMP_EXTRA_COLS)
    for sid in sids:
        row_map, bev_all, picked_eps = load_lidar2d_cache_map(sid, L2D_CACHE, PROC)
        for ep in picked_eps:
            rows = [row_map[(str(eid), int(sidx))] for eid, sidx in zip(ep["episode_id"], ep["sample_index"])]
            bev = bev_all[rows].astype(np.float32)  # (L, 2, 32, 32)
            dt = compute_episode_dt_s(ep["t_sec"].to_numpy(np.float64))
            lok = ep["lid_ok"].to_numpy(np.float32)
            extra = compute_causal_lidar_temporal_features(bev, ep["lid_min_range"].to_numpy(np.float32), dt, lok)
            tab_df = pd.concat([ep[list(LIDAR_FEATS)].reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
            raw_tabs.append(tab_df[lok > 0.5])
            ep_bundles.append((ep, bev.astype(np.float16), tab_df))
    if tstats is None:
        df_c = pd.concat(raw_tabs, ignore_index=True)
        tstats = {c: (float(df_c[c].mean()), max(float(df_c[c].std()), 1e-6)) for c in cols}
    off = 0
    for ep, bev_m, tab_df in ep_bundles:
        L = len(ep)
        lok = ep["lid_ok"].to_numpy(np.float32)
        xt = np.column_stack([
            np.clip(np.nan_to_num(((tab_df[c].to_numpy(np.float32) - tstats[c][0]) / tstats[c][1]) * lok, 0.0), -8.0, 8.0)
            for c in cols
        ]).astype(np.float32)
        bevs.append(bev_m); tabs.append(xt)
        if L >= T:
            blk = ep["blocked"].to_numpy(int)
            y_ep = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
            w_end = np.arange(T - 1, L)
            valid = (blk[w_end] == 0) & (~np.isnan(y_ep[w_end]).all(axis=1))
            if valid.any():
                vi = w_end[valid]
                end_idx.append(off + vi); ys.append(y_ep[vi]); ep_meta.append((ep, vi))
            else:
                ep_meta.append((ep, np.empty(0, dtype=np.int64)))
        else:
            ep_meta.append((ep, np.empty(0, dtype=np.int64)))
        off += L
    return {
        "bev": np.concatenate(bevs, axis=0), "tab": np.concatenate(tabs, axis=0),
        "end_idx": np.concatenate(end_idx, axis=0), "y": np.concatenate(ys, axis=0),
        "ep_meta": ep_meta, "stats": tstats, "cols": cols,
    }


def _train_lidar_bev_plus_temp(name: str, tr_d: dict, va_d: dict, te_d: dict, with_tab: bool, seed: int, device: str, T: int = 10, epochs: int = 16) -> dict:
    _set_seed(seed)
    rng = np.random.default_rng(seed)

    class _BEVTempNet(torch.nn.Module):
        def __init__(self, tab_dim: int, use_tab: bool):
            super().__init__()
            self.bev = BEVCorridorCNNPredictor(out=64, n_out=3, head_kind="gru", res_blocks=True, dropout=0.20)
            self.use_tab = use_tab
            if use_tab:
                self.tab = torch.nn.Sequential(torch.nn.Linear(tab_dim, 32), torch.nn.LayerNorm(32), torch.nn.GELU(), torch.nn.Dropout(0.2))
                self.fuse = torch.nn.Sequential(torch.nn.Linear(96, 64), torch.nn.LayerNorm(64), torch.nn.GELU())
            self.head = self.bev.head

        def forward(self, xb: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
            B, Tw = xb.shape[:2]
            delta = torch.zeros_like(xb[:, :, 1:2])
            if Tw > 1:
                delta[:, 1:] = torch.abs(xb[:, 1:, 1:2] - xb[:, :-1, 1:2])
            corr = self.bev.corridor_map.expand(B, Tw, 1, 32, 32)
            hb = self.bev.net(torch.cat([xb, delta, corr], dim=2).reshape(B * Tw, 4, 32, 32)).reshape(B, Tw, -1)
            if self.use_tab:
                hb = self.fuse(torch.cat([hb, self.tab(xt)], dim=-1))
            return self.head(hb)

    mdl = _BEVTempNet(tr_d["tab"].shape[1], with_tab).to(device)
    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    rel = np.arange(-T + 1, 1, dtype=np.int64)[None, :]
    t0 = time.perf_counter()

    def _pred(d: dict) -> np.ndarray:
        bd = d["bev"]; td = d["tab"]; ei = d["end_idx"]
        zs = []; mdl.eval()
        with torch.no_grad():
            for i in range(0, len(ei), 256):
                gidx = ei[i : i + 256][:, None] + rel
                xb = torch.from_numpy(bd[gidx]).to(device).float()
                xt = torch.from_numpy(td[gidx]).to(device)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(xb, xt).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        best_st = ck["best_model"]
        mdl.load_state_dict(best_st); mdl.eval()
        zv = _pred(va_d); zte = _pred(te_d)
        al, bl = ck["cal"]["a"], ck["cal"]["b"]
        p_val = 1.0 / (1.0 + np.exp(-np.clip(zv * np.asarray(al) + np.asarray(bl), -40.0, 40.0)))
        p_te = 1.0 / (1.0 + np.exp(-np.clip(zte * np.asarray(al) + np.asarray(bl), -40.0, 40.0)))
        thrs = ck["thrs"]
        del mdl; gc.collect()
        if device == "cuda": torch.cuda.empty_cache()
        return {
            "name": name, "seed": seed, "val": _eval_split(va_d["y"], p_val, va_d["ep_meta"], thrs, True),
            "test": _eval_split(te_d["y"], p_te, te_d["ep_meta"], thrs, True),
            "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ckpt_p),
            "elapsed_s": round(time.perf_counter() - t0, 2), "_p_val": p_val, "_p_te": p_te,
        }

    y_tr = tr_d["y"]
    pos_w = torch.tensor([min(float((np.nansum(y_tr[:, h] == 0) + 1.0) / max(float(np.nansum(y_tr[:, h] == 1)), 1.0)), 12.0) for h in range(3)], dtype=torch.float32, device=device)
    pos_idx = np.where(np.nan_to_num(y_tr[:, 1], nan=0.0) > 0.5)[0]
    neg_idx = np.where(~(np.nan_to_num(y_tr[:, 1], nan=0.0) > 0.5))[0]
    n_neg = min(len(neg_idx), max(len(pos_idx) * 4, 15000))
    b_tr = tr_d["bev"]
    t_tr = tr_d["tab"]
    e_tr = tr_d["end_idx"]

    opt = torch.optim.AdamW(mdl.parameters(), lr=1.2e-3, weight_decay=3e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_v, best_st = -1.0, None
    for _ in range(epochs):
        mdl.train()
        order = np.concatenate([pos_idx, rng.choice(neg_idx, size=n_neg, replace=False)])
        rng.shuffle(order)
        for i in range(0, len(order), 192):
            b = order[i : i + 192]
            gidx = e_tr[b][:, None] + rel
            xb = torch.from_numpy(b_tr[gidx]).to(device).float()
            xt = torch.from_numpy(t_tr[gidx]).to(device)
            yb = torch.from_numpy(y_tr[b]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = masked_bce_with_options(mdl(xb, xt), yb, pos_w)
            loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0); opt.step()
        sch.step()
        zv = _pred(va_d)
        m1 = ~np.isnan(va_d["y"][:, 1])
        vp = classification_summary(va_d["y"][m1, 1], 1.0 / (1.0 + np.exp(-np.clip(zv[m1, 1], -40, 40))))["pr_auc"]
        if vp > best_v:
            best_v = vp; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    mdl.load_state_dict(best_st); mdl.eval()
    zv = _pred(va_d); zte = _pred(te_d)
    p_val, [p_te], a_l, b_l = _platt_fit_apply(zv, va_d["y"], [zte])
    thrs = [tune_threshold_val(va_d["y"][~np.isnan(va_d["y"][:, h]), h], p_val[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]
    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO(); torch.save({"best_model": best_st, "cal": {"a": a_l, "b": b_l}, "thrs": thrs}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)
    del b_tr, t_tr, mdl; gc.collect()
    if device == "cuda": torch.cuda.empty_cache()
    return {
        "name": name, "seed": seed, "val": _eval_split(va_d["y"], p_val, va_d["ep_meta"], thrs, True),
        "test": _eval_split(te_d["y"], p_te, te_d["ep_meta"], thrs, True),
        "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ckpt_p),
        "elapsed_s": round(time.perf_counter() - t0, 2), "_p_val": p_val, "_p_te": p_te,
    }


def _build_cam_lidar_pwr_arrays(sids: list[int], corridors: dict, stats: dict | None = None, T: int = 27):
    """Build causal Camera-LOS + 2D-LiDAR BEV/temp + Power64 scalar features strictly for scenarios with cached YOLOv8s."""
    raw_cam, raw_lid, raw_pwr, bundles = [], [], [], []
    p64_maps = _load_p64_maps(tuple(sids))
    for sid in sids:
        lp = L2D_CACHE / f"s{sid:02d}_lidar2d.npz"
        l_map = load_lidar2d_cache_map(sid, L2D_CACHE, PROC) if lp.exists() else None
        det_z = np.load(OBJ_CACHE / f"dets_yolov8s_s{sid}.npz")
        dets = det_z["dets"].astype(np.float32)
        eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        pos = 0
        idx_map_p, mat_p = p64_maps[sid]
        for ep in eps:
            L = len(ep)
            dt = compute_episode_dt_s(ep["t_sec"].to_numpy(np.float64))
            _, los_arr, _, _ = extract_episode_los_tracks(dets[pos : pos + L], ep["t_sec"].to_numpy(np.float64), corridors[sid], tracker_kind="deepsort", conf_thr=0.20)
            los_df = pd.DataFrame(los_arr, columns=LOS_FRAME_COLS)
            pos += L
            prows = [idx_map_p[int(s)] for s in ep["sample_index"].to_numpy(np.int64)]
            pv = ep["pwr_valid"].to_numpy(np.float32)
            p_df, _ = compute_causal_power64_p26(mat_p[prows], dt, pv)
            lok = ep["lid_ok"].to_numpy(np.float32).copy()
            if l_map is not None and (lok > 0.5).any():
                row_map, bev_all, _ = l_map
                lrows = [row_map.get((str(eid), int(sidx)), -1) for eid, sidx in zip(ep["episode_id"], ep["sample_index"])]
                bev_hit = np.array([r >= 0 for r in lrows], dtype=bool)
                bev = np.zeros((L, 2, 32, 32), dtype=np.float32)
                for ri, bi in enumerate(lrows):
                    if bi >= 0:
                        bev[ri] = bev_all[bi]
                lok = np.where(bev_hit, lok, 0.0).astype(np.float32)
                lt_extra = compute_causal_lidar_temporal_features(bev, ep["lid_min_range"].to_numpy(np.float32), dt, lok)
                lt_df = pd.concat([ep[list(LIDAR_FEATS)].reset_index(drop=True), lt_extra.reset_index(drop=True)], axis=1)
            else:
                bev = np.zeros((L, 2, 32, 32), dtype=np.float32)
                lt_df = pd.DataFrame({c: np.zeros(L, dtype=np.float32) for c in list(LIDAR_FEATS) + list(LIDAR_TEMP_EXTRA_COLS)})
            raw_cam.append(los_df); raw_pwr.append(p_df[pv > 0.5])
            if (lok > 0.5).any():
                raw_lid.append(lt_df[lok > 0.5])
            bundles.append((ep, los_df, bev.astype(np.float16), lt_df, p_df, lok))

    cam_cols = list(LOS_FRAME_COLS)
    lid_cols = list(LIDAR_FEATS) + list(LIDAR_TEMP_EXTRA_COLS)
    pwr_cols = list(POWER64_P26_COLS)
    if stats is None:
        df_c = pd.concat(raw_cam, ignore_index=True)
        df_l = pd.concat(raw_lid, ignore_index=True) if raw_lid else pd.DataFrame({c: [0.0, 1.0] for c in lid_cols})
        df_p = pd.concat(raw_pwr, ignore_index=True)
        stats = {
            "cam": {c: (float(df_c[c].mean()), max(float(df_c[c].std()), 1e-6)) for c in cam_cols},
            "lid": {c: (float(df_l[c].mean()), max(float(df_l[c].std()), 1e-6)) for c in lid_cols},
            "pwr": {c: (float(df_p[c].mean()), max(float(df_p[c].std()), 1e-6)) for c in pwr_cols},
        }
    xc_l, xb_l, xl_l, la_l, xp_l, pa_l, e_l, y_l, ep_meta = [], [], [], [], [], [], [], [], []
    off = 0
    for ep, los_df, bev_m, lt_df, p_df, lok in bundles:
        L = len(ep)
        pv = ep["pwr_valid"].to_numpy(np.float32)
        xc = np.column_stack([np.clip(np.nan_to_num((los_df[c].to_numpy(np.float32) - stats["cam"][c][0]) / stats["cam"][c][1], 0.0), -8, 8) for c in cam_cols]).astype(np.float32)
        xl = np.column_stack([np.clip(np.nan_to_num(((lt_df[c].to_numpy(np.float32) - stats["lid"][c][0]) / stats["lid"][c][1]) * lok, 0.0), -8, 8) for c in lid_cols]).astype(np.float32)
        xp = np.column_stack([np.clip(np.nan_to_num(((p_df[c].to_numpy(np.float32) - stats["pwr"][c][0]) / stats["pwr"][c][1]) * pv, 0.0), -8, 8) for c in pwr_cols]).astype(np.float32)
        xc_l.append(xc); xb_l.append(bev_m); xl_l.append(xl); la_l.append(lok); xp_l.append(xp); pa_l.append(pv)
        if L >= T:
            blk = ep["blocked"].to_numpy(int)
            y_ep = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
            w_end = np.arange(T - 1, L)
            valid = (blk[w_end] == 0) & (~np.isnan(y_ep[w_end]).all(axis=1))
            if valid.any():
                vi = w_end[valid]; e_l.append(off + vi); y_l.append(y_ep[vi]); ep_meta.append((ep, vi))
            else:
                ep_meta.append((ep, np.empty(0, dtype=np.int64)))
        else:
            ep_meta.append((ep, np.empty(0, dtype=np.int64)))
        off += L
    return {
        "xc": np.concatenate(xc_l, axis=0), "xb": np.concatenate(xb_l, axis=0), "xl": np.concatenate(xl_l, axis=0),
        "la": np.concatenate(la_l, axis=0), "xp": np.concatenate(xp_l, axis=0), "pa": np.concatenate(pa_l, axis=0),
        "end_idx": np.concatenate(e_l, axis=0), "y": np.concatenate(y_l, axis=0), "ep_meta": ep_meta, "stats": stats,
    }


def run_phase7(device: str, run_cam_fusion: bool = True) -> dict:
    print("\n=== PHASE 7: 2D-LIDAR TEMPORAL FEATURES & IMAGE-SPACE CAM+LIDAR+POWER FUSION ===", flush=True)
    # 7.1 LiDAR-only BEV benchmark on Phase 25 split [25, 26, 29] -> [28] -> [24, 27], AND zero-29 clean split [25, 26] -> [28] -> [24, 27]
    tr_b = _load_lidar_split([25, 26, 29])
    va_b = _load_lidar_split([28], tr_b["stats"])
    te_b = _load_lidar_split([24, 27], tr_b["stats"])
    res_l2d = {}
    for variant, use_tab in (("p26_corridor_res_bev_ref", False), ("p26_lidar_temp_corridor", True)):
        runs = []
        for sd in (0, 1, 2):
            r = _train_lidar_bev_plus_temp(variant, tr_b, va_b, te_b, use_tab, sd, device)
            runs.append(r)
            print(f"  [{variant} s{sd}] Val y1={r['val']['y_1']['pr_auc']:.4f} | Test y1={r['test']['y_1']['pr_auc']:.4f}, y2={r['test']['y_2']['pr_auc']:.4f}", flush=True)
        res_l2d[variant] = runs

    mva = ~np.isnan(va_b["y"][:, 1]); mte = ~np.isnan(te_b["y"][:, 1])
    pv_a = np.mean([r["_p_val"][:, 1] for r in res_l2d["p26_corridor_res_bev_ref"]], axis=0)
    pv_b = np.mean([r["_p_val"][:, 1] for r in res_l2d["p26_lidar_temp_corridor"]], axis=0)
    pt_a = np.mean([r["_p_te"][:, 1] for r in res_l2d["p26_corridor_res_bev_ref"]], axis=0)
    pt_b = np.mean([r["_p_te"][:, 1] for r in res_l2d["p26_lidar_temp_corridor"]], axis=0)
    l2d_diff_val = paired_block_bootstrap_diff(va_b["y"][mva, 1], pv_a[mva], pv_b[mva], n_boot=400, seed=42)
    l2d_diff_test = paired_block_bootstrap_diff(te_b["y"][mte, 1], pt_a[mte], pt_b[mte], n_boot=400, seed=42)

    cam_fusion_res = {}
    if run_cam_fusion and all((OBJ_CACHE / f"dets_yolov8s_s{s}.npz").exists() for s in (17, 20, 21, 24, 25, 28)):
        print("  [7.2] Camera (image-space LOS) + 2D-LiDAR + Power64 Fusion on [25]->[28]->[24] (and [17,25]->[20,28]->[21,24])...", flush=True)
        corridors = load_link_corridors(ROOT / "configs/link_annotations.yaml")
        for tag, tr_s, va_s, te_s in (("lidar_cam_only_25_28_24", [25], [28], [24]), ("mm6_cam_lid_pwr_17_25", [17, 25], [20, 28], [21, 24])):
            tr_c = _build_cam_lidar_pwr_arrays(tr_s, corridors)
            va_c = _build_cam_lidar_pwr_arrays(va_s, corridors, tr_c["stats"])
            te_c = _build_cam_lidar_pwr_arrays(te_s, corridors, tr_c["stats"])
            fusion_runs = []
            for sd in (0, 1, 2):
                _set_seed(sd); rng = np.random.default_rng(sd)
                mdl = CamLidarPowerFusionNet(tr_c["xc"].shape[1], tr_c["xl"].shape[1], tr_c["xp"].shape[1], d=64).to(device)
                y_tr = tr_c["y"]
                pw = torch.tensor([min(float((np.nansum(y_tr[:, h] == 0) + 1.0) / max(float(np.nansum(y_tr[:, h] == 1)), 1.0)), 12.0) for h in range(3)], dtype=torch.float32, device=device)
                pos_idx = np.where(np.nan_to_num(y_tr[:, 1], nan=0.0) > 0.5)[0]
                neg_idx = np.where(~(np.nan_to_num(y_tr[:, 1], nan=0.0) > 0.5))[0]
                n_neg = min(len(neg_idx), max(len(pos_idx) * 4, 15000))
                e_t = tr_c["end_idx"]; rel = np.arange(-26, 1, dtype=np.int64)[None, :]

                def _pf(dc, stride: int = 1):
                    ei = dc["end_idx"][::stride]; zs = []; mdl.eval()
                    with torch.no_grad():
                        for i in range(0, len(ei), 192):
                            gidx = ei[i : i + 192][:, None] + rel
                            xc = torch.from_numpy(dc["xc"][gidx]).to(device)
                            xb = torch.from_numpy(dc["xb"][gidx]).to(device).float()
                            xl = torch.from_numpy(dc["xl"][gidx]).to(device)
                            la = torch.from_numpy(dc["la"][gidx]).to(device)
                            xp = torch.from_numpy(dc["xp"][gidx]).to(device)
                            pa = torch.from_numpy(dc["pa"][gidx]).to(device)
                            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                                zs.append(mdl(xc, xb, xl, la, xp, pa).float().cpu().numpy())
                    return np.concatenate(zs, axis=0)

                opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=3e-4)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
                bv, bst = -1.0, None
                va_sub_y = va_c["y"][::4]
                for _ in range(15):
                    mdl.train()
                    order = np.concatenate([pos_idx, rng.choice(neg_idx, size=n_neg, replace=False)])
                    rng.shuffle(order)
                    for i in range(0, len(order), 192):
                        b = order[i : i + 192]; gidx = e_t[b][:, None] + rel; yb = torch.from_numpy(y_tr[b]).to(device)
                        xc = torch.from_numpy(tr_c["xc"][gidx]).to(device)
                        xb = torch.from_numpy(tr_c["xb"][gidx]).to(device).float()
                        xl = torch.from_numpy(tr_c["xl"][gidx]).to(device)
                        la = torch.from_numpy(tr_c["la"][gidx]).to(device)
                        xp = torch.from_numpy(tr_c["xp"][gidx]).to(device)
                        pa = torch.from_numpy(tr_c["pa"][gidx]).to(device)
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                            loss = masked_bce_with_options(mdl(xc, xb, xl, la, xp, pa), yb, pw)
                        loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0); opt.step()
                    sch.step()
                    zv = _pf(va_c, stride=4); m1 = ~np.isnan(va_sub_y[:, 1])
                    vp = classification_summary(va_sub_y[m1, 1], 1.0 / (1.0 + np.exp(-np.clip(zv[m1, 1], -40, 40))))["pr_auc"]
                    if vp > bv:
                        bv = vp; bst = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                mdl.load_state_dict(bst); mdl.eval()
                zv = _pf(va_c, stride=1); zte = _pf(te_c, stride=1)
                pv, [pt], al, bl = _platt_fit_apply(zv, va_c["y"], [zte])
                thrs = [tune_threshold_val(va_c["y"][~np.isnan(va_c["y"][:, h]), h], pv[~np.isnan(va_c["y"][:, h]), h]) for h in range(3)]
                vm = _eval_split(va_c["y"], pv, va_c["ep_meta"], thrs, True)
                tm = _eval_split(te_c["y"], pt, te_c["ep_meta"], thrs, True)
                ck_p = OUT_DIR / f"{tag}_fusion_s{sd}.pt"
                buf = io.BytesIO(); torch.save({"best_model": bst, "cal": {"a": al, "b": bl}, "thrs": thrs, "stats": tr_c["stats"]}, buf)
                atomic_write_bytes(buf.getvalue(), ck_p)
                fusion_runs.append({"seed": sd, "val": vm, "test": tm, "ckpt": str(ck_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ck_p)})
                print(f"    [{tag} s{sd}] Val y1={vm['y_1']['pr_auc']:.4f} | Test y1={tm['y_1']['pr_auc']:.4f}, y2={tm['y_2']['pr_auc']:.4f}", flush=True)
                del mdl; gc.collect()
                if device == "cuda": torch.cuda.empty_cache()
            cam_fusion_res[tag] = fusion_runs

    def _clean(r_list):
        out = []
        for r in r_list:
            c = dict(r); c.pop("_p_val", None); c.pop("_p_te", None)
            out.append(c)
        return out

    out = {
        "lidar2d_runs": {k: _clean(v) for k, v in res_l2d.items()},
        "lidar2d_paired_val_diff": l2d_diff_val,
        "lidar2d_paired_test_diff": l2d_diff_test,
        "cam_lidar_power_fusion": cam_fusion_res,
        "geometry_note": "Image-space 2D LOS corridor + BEV proximity prior only; NOT metric 3D camera-to-LiDAR calibration.",
    }
    atomic_write_json(out, OUT_DIR / "phase7_lidar_fusion_results.json")
    return out


# =====================================================================
# PHASE 8: 12-SCENARIO ELIGIBILITY MATRIX + 4-FOLD DEV LOSO CV
# =====================================================================
def run_phase8(device: str, run_loso: bool = True) -> dict:
    print("\n=== PHASE 8: 12-SCENARIO ELIGIBILITY MATRIX & DEV LOSO CV ===", flush=True)
    idx_df = pd.read_csv(ROOT / "reports/sample_index.csv")
    rows = []
    for sid, g in idx_df.groupby("scenario_id", sort=True):
        sid = int(sid)
        n_rows = int(len(g))
        n_eps = int(g["episode_id"].nunique())
        blk1 = int((g["blocked"] == 1).sum())
        has_rgb = float(g["rgb_ok"].mean())
        has_pwr = float(g["pwr_valid"].mean())
        has_gps = float(g["gps_ok"].mean())
        has_lid = float(g["lid_ok"].mean())
        has_y8s = (OBJ_CACHE / f"dets_yolov8s_s{sid}.npz").exists()
        role = (
            "dev_train (MM6/ALL11)" if sid in (17, 25) else
            "dev_val (MM6/ALL11)" if sid in (20, 28) else
            "burned_test_legacy (MM6/ALL11)" if sid in (21, 24, 27) else
            "fresh_locked_holdout (Phase26)" if sid in (18, 29) else
            "auxiliary_no_gps (short 150-ep)" if sid == 16 else
            "sensor_train_no_cam_cache"
        )
        rows.append({
            "scenario_id": sid, "rows": n_rows, "episodes": n_eps, "blocked_frames": blk1,
            "blk_pct": round(100.0 * blk1 / max(n_rows, 1), 2),
            "rgb_frac": round(has_rgb, 4), "pwr_frac": round(has_pwr, 4),
            "gps_frac": round(has_gps, 4), "lid2d_frac": round(has_lid, 4),
            "p64_cached": (P64_CACHE / f"s{sid}_pwr64.npz").exists(),
            "y8s_cached": has_y8s,
            "role": role,
            "duplicate_note": "Scenario 22 excluded as verified duplicate of 21; Scenarios 9,31-34 excluded as non-blockage auxiliary tasks.",
        })
    mat_df = pd.DataFrame(rows)
    mat_csv = OUT_DIR / "scenario_eligibility_matrix.csv"
    mat_csv.parent.mkdir(parents=True, exist_ok=True)
    mat_df.to_csv(mat_csv, index=False)

    loso_results = {}
    if run_loso and all((OBJ_CACHE / f"dets_yolov8s_s{s}.npz").exists() for s in (17, 20, 25, 28)):
        corridors = load_link_corridors(ROOT / "configs/link_annotations.yaml")
        # Build LOS frame features once per dev scenario [17, 20, 25, 28]
        dev_data = {}
        cols = list(LOS_FRAME_COLS)
        for sid in (17, 20, 25, 28):
            det_z = np.load(OBJ_CACHE / f"dets_yolov8s_s{sid}.npz")
            dets = det_z["dets"].astype(np.float32)
            eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
            ep_list, pos, tid_off = [], 0, 0
            for ep in eps:
                L = len(ep)
                obj_arr, los_arr, tid_arr, _ = extract_episode_los_tracks(dets[pos : pos + L], ep["t_sec"].to_numpy(np.float64), corridors[sid], tracker_kind="deepsort", conf_thr=0.20)
                los_df = pd.DataFrame(los_arr, columns=LOS_FRAME_COLS)
                pos += L
                tid_arr = np.where(tid_arr >= 0, tid_arr + tid_off, -1)
                tid_off += 10000
                ep_list.append((ep, obj_arr, tid_arr, los_df))
            dev_data[sid] = ep_list

        fold_metrics = []
        for hold_sid in (17, 20, 25, 28):
            tr_sids = [s for s in (17, 20, 25, 28) if s != hold_sid]
            df_tr = pd.concat([los_df for s in tr_sids for _, _, _, los_df in dev_data[s]], ignore_index=True)
            stats = {c: (float(df_tr[c].mean()), max(float(df_tr[c].std()), 1e-6)) for c in cols}

            def _mk(sids_l, T=27):
                xo_l, xf_l, ys, meta = [], [], [], []
                rel = np.arange(-T + 1, 1, dtype=np.int64)[None, :]
                for s in sids_l:
                    for ep, obj_arr, tid_arr, ldf in dev_data[s]:
                        L = len(ep)
                        x = np.column_stack([np.clip(np.nan_to_num((ldf[c].to_numpy(np.float32) - stats[c][0]) / stats[c][1], 0.0), -8, 8) for c in cols]).astype(np.float32)
                        if L >= T:
                            blk = ep["blocked"].to_numpy(int)
                            ye = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
                            we = np.arange(T - 1, L)
                            v = (blk[we] == 0) & (~np.isnan(ye[we]).all(axis=1))
                            if v.any():
                                vi = we[v]
                                xo_l.append(build_track_aligned_windows(obj_arr, tid_arr, vi, win_len=T, max_tracks=8))
                                xf_l.append(x[vi[:, None] + rel])
                                ys.append(ye[vi]); meta.append((ep, vi))
                            else:
                                meta.append((ep, np.empty(0, dtype=np.int64)))
                        else:
                            meta.append((ep, np.empty(0, dtype=np.int64)))
                return np.concatenate(xo_l, axis=0), np.concatenate(xf_l, axis=0), np.concatenate(ys, axis=0), meta

            o_tr, x_tr, ytr, _ = _mk(tr_sids)
            o_ho, x_ho, yho, mho = _mk([hold_sid])
            _set_seed(0); rng = np.random.default_rng(0)
            mdl = GeomAwareTrajectoryTCN(len(OBJ_FEAT_COLS), len(cols), d=64, n_horizons=3, dropout=0.20).to(device)
            pw = torch.tensor([min(float((np.nansum(ytr[:, h] == 0) + 1.0) / max(float(np.nansum(ytr[:, h] == 1)), 1.0)), 12.0) for h in range(3)], dtype=torch.float32, device=device)
            pos_i = np.where(np.nan_to_num(ytr[:, 1], nan=0.0) > 0.5)[0]
            neg_i = np.where(~(np.nan_to_num(ytr[:, 1], nan=0.0) > 0.5))[0]
            opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=3e-4)
            for _ in range(12):
                mdl.train()
                order = np.concatenate([pos_i, rng.choice(neg_i, size=min(len(neg_i), max(len(pos_i) * 4, 15000)), replace=False)])
                rng.shuffle(order)
                for i in range(0, len(order), 256):
                    b = order[i : i + 256]
                    ob = torch.from_numpy(o_tr[b]).to(device); xb = torch.from_numpy(x_tr[b]).to(device); yb = torch.from_numpy(ytr[b]).to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                        loss = masked_bce_with_options(mdl(ob, xb), yb, pw)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0); opt.step()
            mdl.eval()
            zs = []
            with torch.no_grad():
                for i in range(0, len(yho), 512):
                    ob = torch.from_numpy(o_ho[i : i + 512]).to(device); xb = torch.from_numpy(x_ho[i : i + 512]).to(device)
                    zs.append(mdl(ob, xb).float().cpu().numpy())
            zho = np.concatenate(zs, axis=0)
            pho = 1.0 / (1.0 + np.exp(-np.clip(zho, -40.0, 40.0)))
            ev = _eval_split(yho, pho, mho, [0.5, 0.5, 0.5], do_boot=True)
            fold_metrics.append({"holdout_scenario": hold_sid, "y05_pr_auc": ev["y_0.5"]["pr_auc"], "y1_pr_auc": ev["y_1"]["pr_auc"], "y2_pr_auc": ev["y_2"]["pr_auc"], "y1_roc_auc": ev["y_1"]["roc_auc"], "lead_time": ev["lead_time"]})
            print(f"  [LOSO holdout s{hold_sid}] y05={ev['y_0.5']['pr_auc']:.4f}, y1={ev['y_1']['pr_auc']:.4f}, y2={ev['y_2']['pr_auc']:.4f}", flush=True)
            del mdl; gc.collect()
            if device == "cuda": torch.cuda.empty_cache()

        loso_results = {
            "folds": fold_metrics,
            "mean_y1_pr_auc": round(float(np.mean([f["y1_pr_auc"] for f in fold_metrics])), 4),
            "std_y1_pr_auc": round(float(np.std([f["y1_pr_auc"] for f in fold_metrics])), 4),
            "mean_y2_pr_auc": round(float(np.mean([f["y2_pr_auc"] for f in fold_metrics])), 4),
        }

    out = {"matrix_csv": str(mat_csv.relative_to(ROOT)).replace("\\", "/"), "matrix": rows, "dev_loso_cv": loso_results}
    atomic_write_json(out, OUT_DIR / "phase8_coverage_loso.json")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-phase6", action="store_true")
    ap.add_argument("--skip-phase7", action="store_true")
    ap.add_argument("--skip-phase8", action="store_true")
    ap.add_argument("--no-cam-fusion", action="store_true")
    ap.add_argument("--no-loso", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.skip_phase6:
        run_phase6(device)
    if not args.skip_phase7:
        run_phase7(device, run_cam_fusion=not args.no_cam_fusion)
    if not args.skip_phase8:
        run_phase8(device, run_loso=not args.no_loso)


if __name__ == "__main__":
    main()
