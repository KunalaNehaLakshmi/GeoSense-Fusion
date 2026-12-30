"""Phase 22F/G/H — Unified Multimodal Blockage Prediction, Architecture Selection, Calibration, Multi-Seed & Reproduction.

Preserves Phase 21 checkpoints untouched by writing solely to results/real_data/phase22/unified/.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig, oracle_risk, reliability_aware_risk, simulate_handoff
from geosense.models.fusion_model import FusionTemporalModel, count_parameters
from geosense.models.trainer import (
    TrainConfig,
    _window_availability,
    build_arrays,
    drop_modalities,
    ece,
    fit,
    load_checkpoint_into_model,
    predict_proba,
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
OUT_DIR = ROOT / "results/real_data/phase22/unified"
T_WIN = 10

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]

MOD_V2 = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
MOD_V1_SENSOR = {"power": POWER_FEATS, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
            "n": int(m.sum()), "pos": int(yy.sum()), "prevalence": round(float(yy.mean()), 6),
            "threshold": thr,
            "pr_auc": round(float(average_precision_score(yy, pp)), 4),
            "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
            "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4),
            "ece": round(float(ece(yy, pp)), 4), "brier": round(float(brier_score_loss(yy, pp)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
    out["mean_pr_auc"] = round(float(np.mean([out[hc]["pr_auc"] for hc in REAL_HORIZON_COLS])), 4)
    out["mean_roc_auc"] = round(float(np.mean([out[hc]["roc_auc"] for hc in REAL_HORIZON_COLS])), 4)
    return out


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
        "method": f"contiguous_block_bootstrap_{n_blocks}_blocks",
        "n_boot": n_boot,
        "pr_auc_mean": round(float(np.mean(aps)), 4),
        "pr_auc_ci95": [round(float(np.percentile(aps, 2.5)), 4), round(float(np.percentile(aps, 97.5)), 4)],
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
        "roc_auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
    }


def _windows_all_frames(df: pd.DataFrame, mod_cols: dict, T: int = T_WIN) -> dict:
    av = _window_availability(df, mod_cols, AVAIL_MAP, T, None)
    xs = {
        m: sliding_window_view(df[cols].to_numpy(np.float32), T, axis=0).transpose(0, 2, 1) * av[:, :, j : j + 1]
        for j, (m, cols) in enumerate(mod_cols.items())
    }
    return {"x": xs, "y": np.full((len(df) - T + 1, 3), np.nan, np.float32), "avail": av, "names": list(mod_cols)}


def _train_eval_one(
    exp_name: str,
    mod_dict: dict,
    tr_d: dict,
    va_d: dict,
    te_d: dict,
    te_scen_map: dict[int, dict],
    fusion: str,
    head: str,
    d: int,
    lr: float,
    wd: float,
    dropout: float,
    focal: float,
    batch_size: int,
    epochs: int,
    seed: int,
    device: str,
) -> tuple[dict, FusionTemporalModel, np.ndarray, list[float]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.default_rng(seed)
    mdl = FusionTemporalModel({m: len(c) for m, c in mod_dict.items()}, fusion=fusion, head=head, d=d, n_horizons=3)
    ckpt_p = OUT_DIR / f"{exp_name}_s{seed}.pt"
    tcfg = TrainConfig(
        epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=wd, patience=4,
        modality_dropout=dropout, seed=seed, use_amp=(device == "cuda"), use_scheduler=True, focal_gamma=focal,
    )
    fit(mdl, tr_d, va_d, tcfg, ckpt_path=ckpt_p, device=device)
    p_va = predict_proba(mdl, va_d, device=device, batch_size=512)
    thrs = _tune_val_thresholds(va_d["y"], p_va)
    val_met = _eval_full(va_d["y"], p_va, thrs)

    p_te = predict_proba(mdl, te_d, device=device, batch_size=512)
    comb_met = _eval_full(te_d["y"], p_te, thrs)
    per_scen = {
        f"s{sid}": _eval_full(sd["y"], predict_proba(mdl, sd, device=device, batch_size=512), thrs)
        for sid, sd in te_scen_map.items()
    }

    # Save raw test predictions & verify reload reproduction from .pt!
    pred_p = OUT_DIR / f"{exp_name}_s{seed}_test_preds.npz"
    np.savez_compressed(pred_p, y_true=te_d["y"], probs=p_te, meta=te_d["meta"])

    mdl_re = FusionTemporalModel({m: len(c) for m, c in mod_dict.items()}, fusion=fusion, head=head, d=d, n_horizons=3)
    load_checkpoint_into_model(mdl_re, ckpt_p, map_location="cpu")
    p_te_re = predict_proba(mdl_re, te_d, device=device, batch_size=512)
    repro_diff = float(np.max(np.abs(p_te_re - p_te)))

    m1 = ~np.isnan(te_d["y"][:, 1])
    boot_y1 = _block_bootstrap_ci(te_d["y"][m1, 1].astype(int), p_te[m1, 1], n_blocks=20, n_boot=300, seed=42)

    rec = {
        "exp_name": exp_name, "seed": seed, "fusion": fusion, "head": head, "modalities": list(mod_dict.keys()),
        "d": d, "lr": lr, "wd": wd, "dropout": dropout, "focal": focal, "batch_size": batch_size,
        "params": count_parameters(mdl), "elapsed_s": round(time.perf_counter() - t0, 2),
        "val_mean_ap": val_met["mean_pr_auc"], "val_y1_ap": val_met["y_1"]["pr_auc"], "val_y1_ece": val_met["y_1"]["ece"],
        "val_thrs": thrs, "calibration": getattr(mdl, "calibration", None),
        "combined_test": comb_met, "per_scenario_test": per_scen,
        "block_bootstrap_ci95_y1": boot_y1,
        "checkpoint": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": _sha256(ckpt_p),
        "predictions_file": str(pred_p.relative_to(ROOT)).replace("\\", "/"),
        "reload_max_abs_diff": repro_diff,
    }
    return rec, mdl, p_te, thrs


def _run_handoff_suite(mdl, mod_dict, va_eps, te_eps, device: str) -> dict:
    va_valid = [ep for ep in va_eps if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]
    te_valid = [ep for ep in te_eps if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]

    def _raw(ep):
        r = np.zeros(len(ep))
        r[T_WIN - 1 :] = predict_proba(mdl, _windows_all_frames(ep, mod_dict, T_WIN), device=device).max(axis=1)
        r[ep["blocked"].to_numpy() == 1] = 0.0
        return r

    def _rel(ep):
        raw = _raw(ep)
        rel = 0.6 + 0.4 * ep["cam_ok"].to_numpy(float)
        return reliability_aware_risk(raw, rel, ema_alpha=0.65, confirm_steps=2, enter_thr=0.35)

    rc_v = {str(ep["episode_id"].iloc[0]): _raw(ep) for ep in va_valid}
    rc_t = {str(ep["episode_id"].iloc[0]): _raw(ep) for ep in te_valid}
    rl_v = {str(ep["episode_id"].iloc[0]): _rel(ep) for ep in va_valid}
    rl_t = {str(ep["episode_id"].iloc[0]): _rel(ep) for ep in te_valid}

    base_cfg = HandoffConfig()

    def _tune(eps, cache):
        best = (-1e9, 0.5)
        for t in np.arange(0.15, 0.90, 0.05):
            red = sum(simulate_handoff(ep["t_sec"].to_numpy(), cache[str(ep["episode_id"].iloc[0])], (ep["blocked"] == 1).to_numpy(), HandoffConfig(**{**base_cfg.__dict__, "risk_threshold": float(t)}))["outage_reduction_s"] for ep in eps)
            if red > best[0]:
                best = (red, float(t))
        return best[1]

    thr_cost = _tune(va_valid, rc_v)
    thr_rel = _tune(va_valid, rl_v)

    def _run_one(cache_or_fn, thr: float, switch_delay_s: float = 0.05) -> dict:
        c = HandoffConfig(**{**base_cfg.__dict__, "risk_threshold": thr, "switch_delay_s": switch_delay_s})
        per = [
            simulate_handoff(
                ep["t_sec"].to_numpy(),
                cache_or_fn[str(ep["episode_id"].iloc[0])] if isinstance(cache_or_fn, dict) else cache_or_fn(ep),
                (ep["blocked"] == 1).to_numpy(),
                c,
            )
            for ep in te_valid
        ]
        keys = ("n_events", "n_success", "n_late", "n_missed", "n_censored", "n_triggers", "false_alarms", "reactive_outage_s", "proactive_outage_s")
        agg = {k: sum(r[k] for r in per) for k in keys}
        dur_min = sum(float(ep["t_sec"].iloc[-1] - ep["t_sec"].iloc[0]) for ep in te_valid) / 60.0
        agg["duration_min"] = round(dur_min, 3)
        agg["outage_reduction_pct"] = round(100.0 * (agg["reactive_outage_s"] - agg["proactive_outage_s"]) / max(agg["reactive_outage_s"], 1e-9), 2)
        agg["fa_per_min"] = round(agg["false_alarms"] / max(dur_min, 1e-9), 2)
        agg["success_rate"] = round(agg["n_success"] / max(agg["n_events"], 1), 4)
        leads = [e["lead_time_s"] for r in per for e in r["events"] if e["lead_time_s"] is not None]
        if leads:
            a = np.asarray(leads, float)
            agg["lead_time_s"] = {
                "min": round(float(a.min()), 4), "p10": round(float(np.percentile(a, 10)), 4),
                "median": round(float(np.median(a)), 4), "mean": round(float(a.mean()), 4),
                "p90": round(float(np.percentile(a, 90)), 4), "max": round(float(a.max()), 4),
            }
        return agg

    res = {
        "val_thr_cost": round(thr_cost, 2),
        "val_thr_rel": round(thr_rel, 2),
        "reactive_baseline": _run_one(lambda ep: np.zeros(len(ep)), 0.5),
        "champion_fixed_0.50": _run_one(rc_t, 0.5),
        "champion_cost_tuned": _run_one(rc_t, thr_cost),
        "champion_reliability_hysteresis": _run_one(rl_t, thr_rel),
        "oracle_upper_bound": _run_one(lambda ep: oracle_risk(ep["t_sec"].to_numpy(), (ep["blocked"] == 1).to_numpy(), 0.5), 0.5),
        "latency_sweep_cost_tuned": {
            f"{d:.2f}s": _run_one(rc_t, thr_cost, switch_delay_s=d) for d in (0.02, 0.05, 0.10, 0.15, 0.20)
        },
    }
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True

    tr_v2 = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_v2 = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_v2 = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")
    te_v2_scen = {}
    for ep in te_v2:
        te_v2_scen.setdefault(int(ep["scenario_id"].iloc[0]), []).append(ep)

    # 1. Unified Modality-Combination Matrix on multimodal_6_scenarios_v2 (strict Val selection)
    subset_specs = [
        ("mm6_power_only", ["power"], "concat", "gru", 48, 1.5e-3, 1e-4, 0.0, 0.0, 256),
        ("mm6_camera_only", ["vision"], "concat", "gru", 48, 1.5e-3, 1e-4, 0.0, 0.0, 256),
        ("mm6_camera_power_gps", ["vision", "power", "gps"], "gated", "gru", 48, 1.5e-3, 1e-4, 0.25, 0.0, 256),
        ("mm6_lidar2d_power_gps", ["lidar_2d", "power", "gps"], "gated", "gru", 48, 1.5e-3, 1e-4, 0.25, 0.0, 256),
        ("mm6_camera_lidar2d_power", ["vision", "lidar_2d", "power"], "gated", "gru", 48, 1.5e-3, 1e-4, 0.25, 0.0, 256),
        ("mm6_all_gated_tcn_d48", list(MOD_V2.keys()), "gated", "tcn", 48, 1.5e-3, 1e-4, 0.25, 0.0, 256),
        ("mm6_all_gated_tcn_d64_foc", list(MOD_V2.keys()), "gated", "tcn", 64, 6.0e-4, 1e-4, 0.30, 1.0, 128),
        ("mm6_all_moe_cnngru_optuna", list(MOD_V2.keys()), "moe", "cnn_gru", 64, 4.57e-4, 1.02e-4, 0.3466, 1.5, 128),
        ("mm6_all_cross_attn_tcn", list(MOD_V2.keys()), "cross_attn", "tcn", 64, 8.0e-4, 1e-4, 0.25, 1.0, 128),
    ]

    subset_results = {}
    full_candidates = []
    cached_full_arrays = None

    for name, mods, fus, hd, d, lr, wd, dr, foc, bs in subset_specs:
        md = {m: MOD_V2[m] for m in mods}
        tr_d = build_arrays(tr_v2, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        va_d = build_arrays(va_v2, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_d = build_arrays(te_v2, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_sc = {sid: build_arrays(eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for sid, eps in te_v2_scen.items()}
        if mods == list(MOD_V2.keys()):
            cached_full_arrays = (md, tr_d, va_d, te_d, te_sc)

        rec, mdl, _, thrs = _train_eval_one(name, md, tr_d, va_d, te_d, te_sc, fus, hd, d, lr, wd, dr, foc, bs, epochs=14, seed=0, device=device)
        subset_results[name] = rec
        if mods == list(MOD_V2.keys()):
            full_candidates.append((rec["val_mean_ap"], name, mods, fus, hd, d, lr, wd, dr, foc, bs, rec, mdl, thrs))
        print(
            f"[P22-MM6] {name:28s} | Val={rec['val_mean_ap']:.4f} | Test y1={rec['combined_test']['y_1']['pr_auc']:.4f} "
            f"(s21={rec['per_scenario_test']['s21']['y_1']['pr_auc']:.4f}, s24={rec['per_scenario_test']['s24']['y_1']['pr_auc']:.4f}) "
            f"ECE={rec['combined_test']['y_1']['ece']:.4f} | diff={rec['reload_max_abs_diff']:.1e}",
            flush=True,
        )

    # Select TRUE best All-Modality model strictly by Validation Mean PR-AUC!
    full_candidates.sort(key=lambda x: x[0], reverse=True)
    _, champ_name, _, c_fus, c_hd, c_d, c_lr, c_wd, c_dr, c_foc, c_bs, rec_s0, mdl_s0, thrs_s0 = full_candidates[0]
    print(f"\n>>> Phase 22 Validation Winner: {champ_name} (Val Mean AP={rec_s0['val_mean_ap']:.4f}) <<<", flush=True)

    md_full, tr_full, va_full, te_full, te_sc_full = cached_full_arrays
    seed_runs = [rec_s0]
    for sd in (1, 2):
        rec_sd, _, _, _ = _train_eval_one(champ_name, md_full, tr_full, va_full, te_full, te_sc_full, c_fus, c_hd, c_d, c_lr, c_wd, c_dr, c_foc, c_bs, epochs=14, seed=sd, device=device)
        seed_runs.append(rec_sd)

    champ_3seed_agg = {}
    for hc in REAL_HORIZON_COLS:
        aps = [r["combined_test"][hc]["pr_auc"] for r in seed_runs]
        aucs = [r["combined_test"][hc]["roc_auc"] for r in seed_runs]
        f1s = [r["combined_test"][hc]["f1"] for r in seed_runs]
        aps21 = [r["per_scenario_test"]["s21"][hc]["pr_auc"] for r in seed_runs]
        aps24 = [r["per_scenario_test"]["s24"][hc]["pr_auc"] for r in seed_runs]
        champ_3seed_agg[hc] = {
            "pr_auc_mean": round(float(np.mean(aps)), 4), "pr_auc_std": round(float(np.std(aps)), 4),
            "roc_auc_mean": round(float(np.mean(aucs)), 4), "roc_auc_std": round(float(np.std(aucs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4),
            "s21_pr_auc_mean": round(float(np.mean(aps21)), 4), "s21_pr_auc_std": round(float(np.std(aps21)), 4),
            "s24_pr_auc_mean": round(float(np.mean(aps24)), 4), "s24_pr_auc_std": round(float(np.std(aps24)), 4),
        }

    # Stress-test modality dropout on Phase 22 Winner (seed 0)
    robustness = {}
    for cname, drops in (("clean", []), ("drop_vision", ["vision"]), ("drop_power", ["power"]), ("drop_gps", ["gps"]), ("drop_lidar_2d", ["lidar_2d"])):
        d_sub = drop_modalities(te_full, drops) if drops else te_full
        robustness[cname] = _eval_full(d_sub["y"], predict_proba(mdl_s0, d_sub, device=device, batch_size=512), thrs_s0)

    # Calibrated Handoff simulation on Phase 22 Winner (seed 0)
    handoff_p22 = _run_handoff_suite(mdl_s0, md_full, va_v2, te_v2, device)

    # 2. All-11 Scenarios Sensor-Only Comparison (Power vs Gated+TCN 2D-LiDAR+Power+GPS across s21, s24, s27)
    tr_11 = pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl")
    va_11 = pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl")
    te_11 = pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl")
    te_11_scen = {}
    for ep in te_11:
        te_11_scen.setdefault(int(ep["scenario_id"].iloc[0]), []).append(ep)

    all11_results = {}
    for ename, mods, fus, hd, bs in (
        ("all11_power_only", ["power"], "concat", "gru", 256),
        ("all11_lidar2d_power_gps_gated_tcn", ["lidar_2d", "power", "gps"], "gated", "tcn", 256),
    ):
        md11 = {m: MOD_V1_SENSOR[m] for m in mods}
        tr_d11 = build_arrays(tr_11, md11, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        va_d11 = build_arrays(va_11, md11, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_d11 = build_arrays(te_11, md11, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_sc11 = {sid: build_arrays(eps, md11, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for sid, eps in te_11_scen.items()}
        rec11, _, _, _ = _train_eval_one(ename, md11, tr_d11, va_d11, te_d11, te_sc11, fus, hd, 48, 1.5e-3, 1e-4, 0.25 if len(mods) > 1 else 0.0, 0.0, bs, epochs=12, seed=0, device=device)
        all11_results[ename] = rec11
        print(
            f"[P22-ALL11] {ename:34s} | Val={rec11['val_mean_ap']:.4f} | Test y05={rec11['combined_test']['y_0.5']['pr_auc']:.4f} "
            f"(s27 y05={rec11['per_scenario_test']['s27']['y_0.5']['pr_auc']:.4f}, y1={rec11['per_scenario_test']['s27']['y_1']['pr_auc']:.4f})",
            flush=True,
        )

    summary = {
        "device": device,
        "mm6_experiments": subset_results,
        "phase22_val_selected_champion": champ_name,
        "champion_3seed_runs": seed_runs,
        "champion_3seed_agg": champ_3seed_agg,
        "champion_robustness_seed0": robustness,
        "champion_handoff_seed0": handoff_p22,
        "all11_sensor_experiments": all11_results,
    }
    atomic_write_json(summary, OUT_DIR / "phase22_unified_summary.json")
    print(f"Saved {OUT_DIR / 'phase22_unified_summary.json'}")


if __name__ == "__main__":
    main()
