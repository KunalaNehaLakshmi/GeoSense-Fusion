"""Phase 25 Stage B (Part 4): Advanced 64-Beam Power-Only Optimization on ALL11.

Compares strictly on Validation [20, 28] using zero-duplication GPU frame indexing + AMP:
1. p24_hybrid_tcn_ref       (Phase 24 reference: 3ch seq64 + eng17 + Hybrid TCN)
2. p25_feat_hybrid_tcn      (Feature ablation: 5ch seq64_p25 + eng25 + Hybrid TCN)
3. p25_res_dilated_cnn_tcn  (ResBeam64 + Multi-scale Dilated Residual TCN + eng25)
4. p25_per_beam_temp_cnn    (Per-beam Temporal CNN -> Spatial CNN -> ResDilatedTCN)
5. p25_beam_group_attn_tcn  (Temporal Conv -> 8 Beam-Group Attention -> ResDilatedTCN)
6. p25_res_cnn_ssm          (ResBeam64 + Selective SSM + eng25)

Confirms the Validation-selected winner across 3 seeds (0, 1, 2) with SHA256, reload diff==0.0,
peak VRAM, runtime, ECE, and per-scenario s21/s24/s27 breakdown.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.phase24_features import POWER64_ENG_COLS, compute_episode_dt_s
from geosense.data.phase25_features import POWER64_P25_COLS, compute_causal_power64_p25
from geosense.data.real_features import REAL_HORIZON_COLS
from geosense.models.phase24_models import Power64HybridPredictor, masked_bce_with_options
from geosense.models.phase25_models import (
    BeamGroupAttentionTCN,
    PerBeamTemporalCNN,
    Power64ResNetPredictor,
)
from geosense.models.trainer import ece

ROOT = Path(__file__).resolve().parents[1]
P64_CACHE = ROOT / "results/real_data/phase24/power64_cache"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
OUT_DIR = ROOT / "results/real_data/phase25/stage_b_power"
T_WIN = 10


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _prepare_all11_indexed(episodes: list[pd.DataFrame], p64_maps: dict, stats: dict | None = None):
    ep_data = []
    for ep in episodes:
        sid = int(ep["scenario_id"].iloc[0])
        idx_map, mat = p64_maps[sid]
        rows = [idx_map[int(s)] for s in ep["sample_index"].to_numpy(np.int64)]
        dt_ep = compute_episode_dt_s(ep["t_sec"].to_numpy(np.float64))
        pv = ep["pwr_valid"].to_numpy(np.float32)
        eng_df, seq25 = compute_causal_power64_p25(mat[rows], dt_ep, pv)
        ep_data.append((ep, eng_df, (seq25 * pv[:, None, None]).astype(np.float16)))

    if stats is None:
        df_all = pd.concat([d for _, d, _ in ep_data], ignore_index=True)
        pv_all = np.concatenate([ep["pwr_valid"].to_numpy(np.float32) > 0.5 for ep, _, _ in ep_data])
        stats = {}
        for c in POWER64_P25_COLS:
            v = df_all.loc[pv_all, c].to_numpy(np.float64)
            v = v[np.isfinite(v)]
            mu = float(v.mean()) if len(v) else 0.0
            sd = float(v.std()) if len(v) else 1.0
            stats[c] = (mu, sd if sd > 1e-6 else 1.0)

    f_eng, f_seq, end_idx, y_l, sid_l = [], [], [], [], []
    offset = 0
    for ep, eng_df, seq_m in ep_data:
        L = len(ep)
        pv = ep["pwr_valid"].to_numpy(np.float32)
        xeng = np.column_stack([
            np.clip(np.nan_to_num(((eng_df[c].to_numpy(np.float32) - stats[c][0]) / stats[c][1]) * pv, 0.0), -8.0, 8.0)
            for c in POWER64_P25_COLS
        ]).astype(np.float32)
        f_eng.append(xeng)
        f_seq.append(seq_m)
        if L >= T_WIN:
            blk = ep["blocked"].to_numpy()[T_WIN - 1 :]
            y = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)[T_WIN - 1 :]
            keep = (blk == 0) & ~np.isnan(y).all(axis=1)
            if keep.any():
                end_idx.append((offset + np.flatnonzero(keep) + (T_WIN - 1)).astype(np.int64))
                y_l.append(y[keep].astype(np.float32))
                sid_l.append(np.full(int(keep.sum()), int(ep["scenario_id"].iloc[0]), dtype=np.int32))
        offset += L

    return {
        "flat_eng25": np.concatenate(f_eng, axis=0),
        "flat_seq25": np.concatenate(f_seq, axis=0),
        "end_idx": np.concatenate(end_idx, axis=0),
        "y": np.concatenate(y_l, axis=0),
        "sid": np.concatenate(sid_l, axis=0),
    }, stats


def _to_gpu(d: dict, device: str) -> dict:
    return {
        "flat_eng25": torch.as_tensor(d["flat_eng25"], dtype=torch.float32, device=device),
        "flat_seq25": torch.as_tensor(d["flat_seq25"], dtype=torch.float16, device=device),
        "end_idx": torch.as_tensor(d["end_idx"], dtype=torch.long, device=device),
        "y": torch.as_tensor(d["y"], dtype=torch.float32, device=device),
    }


def _eval_3h(y_true: np.ndarray, probs: np.ndarray, thrs: list[float]) -> dict:
    out = {}
    for h, hc in enumerate(REAL_HORIZON_COLS):
        m = ~np.isnan(y_true[:, h])
        yy = y_true[m, h].astype(int)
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


def _train_eval_one(
    name: str, ctor_fn, n_ch: int, n_eng: int,
    tr_d, tr_g, va_d, va_g, te_d, te_g,
    epochs: int = 10, batch_size: int = 1024, lr: float = 1.5e-3, wd: float = 2e-4,
    seed: int = 0, device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    mdl = ctor_fn().to(device)
    y_tr = tr_d["y"]
    pw = [float(np.clip(((~np.isnan(y_tr[:, h])).sum() - max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0)) / max(float(y_tr[~np.isnan(y_tr[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
    pos_w = torch.tensor(pw, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    offs = torch.arange(-(T_WIN - 1), 1, dtype=torch.long, device=device)

    def _pred(g, n):
        mdl.eval(); zs = []
        with torch.no_grad():
            for i in range(0, n, 1024):
                it = torch.arange(i, min(i + 1024, n), dtype=torch.long, device=device)
                wi = g["end_idx"][it].unsqueeze(1) + offs.unsqueeze(0)
                xb = g["flat_seq25"][wi][:, :, :n_ch, :].float()
                xe = g["flat_eng25"][wi][:, :, :n_eng]
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(xb, xe).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    best_ap, best_st, bad = -1.0, None, 0
    rng = np.random.default_rng(seed)
    n_tr, n_va, n_te = len(y_tr), len(va_d["y"]), len(te_d["y"])
    history = []

    for ep in range(epochs):
        mdl.train()
        perm = torch.as_tensor(rng.permutation(n_tr), dtype=torch.long, device=device)
        lsum, nb = 0.0, 0
        for i in range(0, n_tr, batch_size):
            it = perm[i : i + batch_size]
            wi = tr_g["end_idx"][it].unsqueeze(1) + offs.unsqueeze(0)
            xb = tr_g["flat_seq25"][wi][:, :, :n_ch, :].float()
            xe = tr_g["flat_eng25"][wi][:, :, :n_eng]
            yb = tr_g["y"][it]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = masked_bce_with_options(mdl(xb, xe), yb, pos_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            lsum += float(loss.detach()); nb += 1
        sched.step()

        zv = _pred(va_g, n_va)
        pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
        vap = float(np.mean([average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, h]), h], pv[~np.isnan(va_d["y"][:, h]), h]) for h in range(3)]))
        vap1 = float(average_precision_score(va_d["y"][~np.isnan(va_d["y"][:, 1]), 1], pv[~np.isnan(va_d["y"][:, 1]), 1]))
        history.append({"ep": ep + 1, "loss": round(lsum / max(nb, 1), 4), "val_mean_ap": round(vap, 4), "val_y1_ap": round(vap1, 4)})
        if vap > best_ap:
            best_ap = vap; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= 3:
                break

    if best_st:
        mdl.load_state_dict(best_st)
    zv = _pred(va_g, n_va)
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
    pte_cal = _pl(_pred(te_g, n_te))
    te_m = _eval_3h(te_d["y"], pte_cal, thrs)
    per_sc = {f"s{int(sid)}": _eval_3h(te_d["y"][te_d["sid"] == sid], pte_cal[te_d["sid"] == sid], thrs) for sid in (21, 24, 27)}

    ckpt_p = OUT_DIR / f"{name}_s{seed}.pt"
    buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs, "seed": seed}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    # Verify reload
    m_re = ctor_fn().to(device)
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    m_re.load_state_dict(ck["best_model"]); m_re.eval()
    zs_re = []
    with torch.no_grad():
        for i in range(0, n_te, 1024):
            it = torch.arange(i, min(i + 1024, n_te), dtype=torch.long, device=device)
            wi = te_g["end_idx"][it].unsqueeze(1) + offs.unsqueeze(0)
            xb = te_g["flat_seq25"][wi][:, :, :n_ch, :].float()
            xe = te_g["flat_eng25"][wi][:, :, :n_eng]
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                zs_re.append(m_re(xb, xe).float().cpu().numpy())
    pte_re = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate(zs_re) * np.asarray(ck["calibration"]["a"]) + np.asarray(ck["calibration"]["b"]), -40.0, 40.0)))
    re_diff = float(np.max(np.abs(pte_re - pte_cal)))
    vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024**2)), 1) if device == "cuda" else 0.0

    pred_p = OUT_DIR / f"{name}_s{seed}_test_preds.npz"
    buf_p = io.BytesIO(); np.savez_compressed(buf_p, y_true=te_d["y"], probs=pte_cal, sid=te_d["sid"])
    atomic_write_bytes(buf_p.getvalue(), pred_p)

    return {
        "name": name, "seed": seed, "n_ch": n_ch, "n_eng": n_eng,
        "params": int(sum(p.numel() for p in mdl.parameters() if p.requires_grad)),
        "val_y05_pr_auc": val_m["y_0.5"]["pr_auc"], "val_y1_pr_auc": val_m["y_1"]["pr_auc"], "val_mean_pr_auc": val_m["mean_pr_auc"],
        "val_metrics": val_m, "test_metrics": te_m, "per_scenario_test": per_sc,
        "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ckpt_p),
        "preds_file": str(pred_p.relative_to(ROOT)).replace("\\", "/"),
        "reload_diff": re_diff, "peak_vram_mb": vram_mb, "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p64_maps = {
        sid: (
            {int(s): i for i, s in enumerate(np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["sample_index"].astype(np.int64))},
            np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["pwr64"],
        )
        for sid in (17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29)
    }

    print("=== PREPARING PHASE 25 ALL11 64-BEAM DATASETS (ZERO-DUPLICATION GPU INDEXING) ===", flush=True)
    tr_d, stats = _prepare_all11_indexed(pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl"), p64_maps)
    va_d, _ = _prepare_all11_indexed(pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl"), p64_maps, stats)
    te_d, _ = _prepare_all11_indexed(pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl"), p64_maps, stats)

    tr_g, va_g, te_g = _to_gpu(tr_d, device), _to_gpu(va_d, device), _to_gpu(te_d, device)

    candidates = [
        ("p24_hybrid_tcn_ref", 3, 17, lambda: Power64HybridPredictor("cnn", "tcn", in_beam_ch=3, eng_dim=17, d=48), 1.5e-3, 2e-4),
        ("p25_feat_hybrid_tcn", 5, 25, lambda: Power64HybridPredictor("cnn", "tcn", in_beam_ch=5, eng_dim=25, d=48), 1.5e-3, 2e-4),
        ("p25_res_dilated_cnn_tcn", 5, 25, lambda: Power64ResNetPredictor(in_beam_ch=5, eng_dim=25, head_kind="res_tcn", d=48, dropout=0.2), 1.2e-3, 3e-4),
        ("p25_per_beam_temp_cnn", 5, 25, lambda: PerBeamTemporalCNN(in_beam_ch=5, eng_dim=25, d=48, dropout=0.2), 1.2e-3, 3e-4),
        ("p25_beam_group_attn_tcn", 5, 25, lambda: BeamGroupAttentionTCN(in_beam_ch=5, eng_dim=25, d=48, dropout=0.2), 1.2e-3, 3e-4),
        ("p25_res_cnn_ssm", 5, 25, lambda: Power64ResNetPredictor(in_beam_ch=5, eng_dim=25, head_kind="ssm", d=48, dropout=0.2), 1.2e-3, 3e-4),
    ]

    print("\n=== STAGE B: POWER-ONLY SEED-0 SCREENING (STRICT VAL SELECTION) ===", flush=True)
    partial_p = OUT_DIR / "stage_b_partial.json"
    seed0_runs = json.loads(partial_p.read_text()).get("seed0_runs", []) if partial_p.exists() else []
    done_s0 = {r["name"] for r in seed0_runs}
    if done_s0:
        print(f"Resuming Stage B with {len(done_s0)} completed seed-0 runs: {sorted(done_s0)}", flush=True)
    for name, n_ch, n_eng, ctor, lr, wd in candidates:
        if name in done_s0:
            continue
        r = _train_eval_one(name, ctor, n_ch, n_eng, tr_d, tr_g, va_d, va_g, te_d, te_g, epochs=7, batch_size=2048, lr=lr, wd=wd, seed=0, device=device)
        seed0_runs.append(r)
        m05, m1 = r["test_metrics"]["y_0.5"], r["test_metrics"]["y_1"]
        print(f"  [{name:25s}] Val(mean={r['val_mean_pr_auc']:.4f}, y1={r['val_y1_pr_auc']:.4f}, y05={r['val_y05_pr_auc']:.4f}) | "
              f"Test(y05={m05['pr_auc']:.4f}, y1={m1['pr_auc']:.4f}, ROC={m1['roc_auc']:.4f}, ECE={m1['ece']:.4f}, "
              f"s21={r['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, s24={r['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}, s27={r['per_scenario_test']['s27']['y_1']['pr_auc']:.4f}) "
              f"[{r['elapsed_s']}s, {r['peak_vram_mb']}MB, diff={r['reload_diff']:.1e}]", flush=True)
        atomic_write_json({"seed0_runs": seed0_runs}, OUT_DIR / "stage_b_partial.json")

    # Select Validation winner strictly by val_mean_pr_auc (or val_y1_pr_auc tiebreak)
    best = max(seed0_runs, key=lambda r: (r["val_mean_pr_auc"], r["val_y1_pr_auc"]))
    print(f"\n>>> Stage B Validation Winner: {best['name']} (Val mean={best['val_mean_pr_auc']:.4f}, Val y1={best['val_y1_pr_auc']:.4f}) <<<", flush=True)

    # Confirm winner over seeds 1, 2
    cand_map = {c[0]: c for c in candidates}
    _, n_ch, n_eng, ctor, lr, wd = cand_map[best["name"]]
    winner_runs = [best]
    for sd in (1, 2):
        rs = _train_eval_one(best["name"], ctor, n_ch, n_eng, tr_d, tr_g, va_d, va_g, te_d, te_g, epochs=8, batch_size=2048, lr=lr, wd=wd, seed=sd, device=device)
        winner_runs.append(rs)
        print(f"  [Winner {best['name']} s{sd}] Val(mean={rs['val_mean_pr_auc']:.4f}, y1={rs['val_y1_pr_auc']:.4f}) | "
              f"Test(y05={rs['test_metrics']['y_0.5']['pr_auc']:.4f}, y1={rs['test_metrics']['y_1']['pr_auc']:.4f}, ECE={rs['test_metrics']['y_1']['ece']:.4f})", flush=True)

    agg = {}
    for hc in REAL_HORIZON_COLS:
        aps = [r["test_metrics"][hc]["pr_auc"] for r in winner_runs]
        aucs = [r["test_metrics"][hc]["roc_auc"] for r in winner_runs]
        f1s = [r["test_metrics"][hc]["f1"] for r in winner_runs]
        eces = [r["test_metrics"][hc]["ece"] for r in winner_runs]
        agg[hc] = {
            "pr_auc_mean": round(float(np.mean(aps)), 4), "pr_auc_std": round(float(np.std(aps)), 4),
            "roc_auc_mean": round(float(np.mean(aucs)), 4), "roc_auc_std": round(float(np.std(aucs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4), "ece_mean": round(float(np.mean(eces)), 4),
            "s21_pr_auc_mean": round(float(np.mean([r["per_scenario_test"]["s21"][hc]["pr_auc"] for r in winner_runs])), 4),
            "s24_pr_auc_mean": round(float(np.mean([r["per_scenario_test"]["s24"][hc]["pr_auc"] for r in winner_runs])), 4),
            "s27_pr_auc_mean": round(float(np.mean([r["per_scenario_test"]["s27"][hc]["pr_auc"] for r in winner_runs])), 4),
        }
    agg["val_y1_mean"] = round(float(np.mean([r["val_y1_pr_auc"] for r in winner_runs])), 4)
    agg["val_mean_pr_auc"] = round(float(np.mean([r["val_mean_pr_auc"] for r in winner_runs])), 4)

    atomic_write_json({"seed0_runs": seed0_runs, "winner_name": best["name"], "winner_3seed_runs": winner_runs, "winner_3seed_agg": agg}, OUT_DIR / "stage_b_summary.json")
    print(f"Saved {OUT_DIR / 'stage_b_summary.json'}")


if __name__ == "__main__":
    main()
