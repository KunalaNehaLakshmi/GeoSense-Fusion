"""Phases 8, 10, 11, 12, 13, 14, 15, 16: Advanced Fusion, Temporal Models, SSL Pretraining,
Optuna HPO (Val-Only), Iterative Improvement Loop (A-H), Frozen Test, Robustness, and Handoff.
"""
from __future__ import annotations
import copy, io, json, sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig, oracle_risk, reliability_aware_risk, simulate_handoff
from geosense.evaluation.calibration import fit_isotonic
from geosense.models.fusion_model import FusionTemporalModel, count_parameters, inference_latency_ms
from geosense.models.trainer import TrainConfig, build_arrays, drop_modalities, ece, export_model, fit, predict_logits, predict_proba
from numpy.lib.stride_tricks import sliding_window_view


SPLIT_V1 = Path("data/splits/real_data/multimodal_6_scenarios")
SPLIT_V2 = Path("data/splits/real_data/multimodal_6_scenarios_v2")
OUT_DIR = Path("results/real_data/advanced_research")
FIG_DIR = Path("results/figures")
OPTUNA_DB = OUT_DIR / "optuna_geosense_v2.db"

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]

MOD_V1 = {"vision": VISION_FEATS, "power": POWER_FEATS, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS}
MOD_V2 = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


def eval_horizons(y_true: np.ndarray, probs: np.ndarray, thresholds: list[float] | None = None) -> dict:
    out = {}
    for h, hc in enumerate(REAL_HORIZON_COLS):
        m = ~np.isnan(y_true[:, h])
        yy = y_true[m, h].astype(int)
        pp = np.clip(probs[m, h].astype(float), 1e-7, 1.0 - 1e-7)
        thr = 0.5 if thresholds is None else float(thresholds[h])
        _, _, f1, _ = precision_recall_fscore_support(yy, (pp >= thr).astype(int), average="binary", zero_division=0)
        out[hc] = {
            "n": int(m.sum()), "pos": int(yy.sum()),
            "pr_auc": float(average_precision_score(yy, pp)),
            "roc_auc": float(roc_auc_score(yy, pp)),
            "f1": float(f1),
            "ece": float(ece(yy, pp)),
            "brier": float(brier_score_loss(yy, pp)),
        }
    out["mean_pr_auc"] = float(np.mean([out[hc]["pr_auc"] for hc in REAL_HORIZON_COLS]))
    out["mean_roc_auc"] = float(np.mean([out[hc]["roc_auc"] for hc in REAL_HORIZON_COLS]))
    return out


def tune_val_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> list[float]:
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


def pretrain_ssl_masked_reconstruction(tr_data: dict, mod_cols: dict, fusion: str, head: str, d: int, device: str, epochs: int = 8) -> dict:
    """Self-supervised masked sensor token reconstruction on unlabeled TRAIN windows (zero label leakage)."""
    model = FusionTemporalModel({m: len(cols) for m, cols in mod_cols.items()}, fusion=fusion, head=head, d=d, n_horizons=len(REAL_HORIZON_COLS)).to(device)
    # Auxiliary reconstruction heads from last fused token -> modality last frame vector
    rec_heads = nn.ModuleDict({m: nn.Linear(d, len(cols)) for m, cols in mod_cols.items()}).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(rec_heads.parameters()), lr=1.5e-3, weight_decay=1e-4)
    rng = np.random.default_rng(123)
    n = len(tr_data["avail"])
    M = len(mod_cols)
    names = list(mod_cols)
    xt = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in tr_data["x"].items()}
    at = torch.as_tensor(tr_data["avail"], dtype=torch.float32)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train(); rec_heads.train()
        perm = rng.permutation(n)
        for i in range(0, n, 256):
            idx = torch.as_tensor(perm[i : i + 256], dtype=torch.long)
            xb = {k: v[idx].to(device) for k, v in xt.items()}
            ab = at[idx].to(device)
            # Randomly mask one available modality at input and reconstruct its last timestep!
            drop = torch.as_tensor(rng.random((len(idx), M)) < 0.30, device=device)
            drop[drop.all(dim=1)] = False
            ab_in = ab * (~drop).float().unsqueeze(1)
            xb_in = {nm: xb[nm] * ab_in[:, :, j : j + 1] for j, nm in enumerate(names)}
            B, T, _ = ab_in.shape
            tokens = torch.stack([model.proj[nm](xb_in[nm] * ab_in[:, :, j : j + 1]) for j, nm in enumerate(names)], dim=2)
            fused = model.fusion(tokens.reshape(B * T, M, -1), ab_in.reshape(B * T, M)).reshape(B, T, -1)
            h_last = fused[:, -1, :]
            loss = 0.0
            for j, nm in enumerate(names):
                pred_m = rec_heads[nm](h_last)
                mask_m = (ab[:, -1, j] > 0.5).unsqueeze(-1)
                if mask_m.any():
                    loss = loss + nn.functional.mse_loss(pred_m[mask_m.squeeze(-1)], xb[nm][:, -1, :][mask_m.squeeze(-1)])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return {"proj_state": copy.deepcopy(model.proj.state_dict()), "fusion_state": copy.deepcopy(model.fusion.state_dict()), "elapsed_s": round(time.perf_counter() - t0, 2)}


def bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 300, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aps, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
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


def _windows_all_frames(df: pd.DataFrame, mod_cols: dict, T: int = 10) -> dict:
    from geosense.models.trainer import _window_availability
    md = mod_cols
    av = _window_availability(df, md, AVAIL_MAP, T, None)
    xs = {
        m: sliding_window_view(df[cols].to_numpy(np.float32), T, axis=0).transpose(0, 2, 1) * av[:, :, j : j + 1]
        for j, (m, cols) in enumerate(md.items())
    }
    return {"x": xs, "y": np.full((len(df) - T + 1, 3), np.nan, np.float32), "avail": av, "names": list(md)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== GeoSense-Fusion Advanced Research Pipeline on {device} ===", flush=True)

    # Load V1 & V2 splits strictly separated
    tr_v1 = pd.read_pickle(SPLIT_V1 / "train_episodes.pkl")
    va_v1 = pd.read_pickle(SPLIT_V1 / "val_episodes.pkl")
    tr_v2 = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_v2 = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_v2 = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")

    te_by_scen = {}
    for ep in te_v2:
        te_by_scen.setdefault(int(ep["scenario_id"].iloc[0]), []).append(ep)

    tr_d1 = build_arrays(tr_v1, MOD_V1, T=10, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    va_d1 = build_arrays(va_v1, MOD_V1, T=10, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)

    # Cache V2 arrays for T in {8, 10, 14}
    tr_d2_map = {T: build_arrays(tr_v2, MOD_V2, T=T, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for T in (8, 10, 14)}
    va_d2_map = {T: build_arrays(va_v2, MOD_V2, T=T, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for T in (8, 10, 14)}

    registry = []

    def _run_val_exp(exp_id: str, iter_name: str, tr_d, va_d, mod_cols: dict, fusion: str, head: str, d: int = 48,
                     lr: float = 1.5e-3, wd: float = 1e-4, dropout: float = 0.25, focal: float = 0.0,
                     batch_size: int = 256, epochs: int = 16, T: int = 10, seed: int = 0, ssl_init: dict | None = None):
        t0 = time.perf_counter()
        mdl = FusionTemporalModel({m: len(c) for m, c in mod_cols.items()}, fusion=fusion, head=head, d=d, n_horizons=3)
        if ssl_init is not None:
            mdl.proj.load_state_dict(ssl_init["proj_state"])
            mdl.fusion.load_state_dict(ssl_init["fusion_state"])
        tcfg = TrainConfig(
            epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=wd, patience=5,
            modality_dropout=dropout, seed=seed, use_amp=(device == "cuda"), use_scheduler=True, focal_gamma=focal,
        )
        fit(mdl, tr_d, va_d, tcfg, device=device)
        p_va = predict_proba(mdl, va_d, device=device, batch_size=512)
        thrs = tune_val_thresholds(va_d["y"], p_va)
        vm = eval_horizons(va_d["y"], p_va, thresholds=thrs)
        # Measure single-sample GPU/CPU latency
        ex_x = {m: torch.as_tensor(va_d["x"][m][:1], device=device) for m in mdl.names}
        ex_a = torch.as_tensor(va_d["avail"][:1], device=device)
        lat_ms = inference_latency_ms(mdl, ex_x, ex_a, repeats=20)
        rec = {
            "exp_id": exp_id, "iteration": iter_name, "fusion": fusion, "head": head, "d": d, "T": T,
            "lr": lr, "wd": wd, "dropout": dropout, "focal_gamma": focal, "batch_size": batch_size,
            "ssl": ssl_init is not None, "seed": seed, "params": count_parameters(mdl),
            "elapsed_s": round(time.perf_counter() - t0, 2), "latency_ms": round(lat_ms, 3),
            "val_mean_ap": round(vm["mean_pr_auc"], 4), "val_mean_auc": round(vm["mean_roc_auc"], 4),
            "val_y05_ap": round(vm["y_0.5"]["pr_auc"], 4), "val_y1_ap": round(vm["y_1"]["pr_auc"], 4),
            "val_y2_ap": round(vm["y_2"]["pr_auc"], 4), "val_y1_ece": round(vm["y_1"]["ece"], 4),
            "val_thrs": thrs,
        }
        registry.append(rec)
        print(f"[{iter_name}] {exp_id:28s} | Val MeanAP={rec['val_mean_ap']:.4f} (y1={rec['val_y1_ap']:.4f}, y2={rec['val_y2_ap']:.4f}) AUC={rec['val_mean_auc']:.4f} ({rec['elapsed_s']}s)", flush=True)
        return rec, mdl

    # === ITERATION A & B: V1 vs V2 Feature Baseline on Validation ===
    rec_a, _ = _run_val_exp("iterA_v1_gated_gru", "IterA_DataHygiene", tr_d1, va_d1, MOD_V1, "gated", "gru", epochs=16)
    rec_b, _ = _run_val_exp("iterB_v2_gated_gru", "IterB_FeaturesV2", tr_d2_map[10], va_d2_map[10], MOD_V2, "gated", "gru", epochs=16)
    # Pick stronger feature set for subsequent iterations
    use_v2 = rec_b["val_mean_ap"] >= rec_a["val_mean_ap"]
    tr_use_map = tr_d2_map if use_v2 else {10: tr_d1}
    va_use_map = va_d2_map if use_v2 else {10: va_d1}
    mod_use = MOD_V2 if use_v2 else MOD_V1

    # === ITERATION C: Advanced Fusion & Temporal Architecture Comparison (Val-Only) ===
    arch_candidates = [
        ("iterC_concat_gru", "concat", "gru"),
        ("iterC_transformer_gru", "transformer", "gru"),
        ("iterC_cross_attn_gru", "cross_attn", "gru"),
        ("iterC_moe_gru", "moe", "gru"),
        ("iterC_late_gru", "late", "gru"),
        ("iterC_gated_lstm", "gated", "lstm"),
        ("iterC_gated_cnn_gru", "gated", "cnn_gru"),
        ("iterC_gated_tcn", "gated", "tcn"),
        ("iterC_moe_tcn", "moe", "tcn"),
        ("iterC_moe_cnn_gru", "moe", "cnn_gru"),
        ("iterC_transformer_tf_enc", "transformer", "tf_enc"),
        ("iterC_cross_attn_ssm", "cross_attn", "ssm"),
    ]
    for eid, fus, hd in arch_candidates:
        _run_val_exp(eid, "IterC_Architectures", tr_use_map[10], va_use_map[10], mod_use, fus, hd, epochs=16)

    # === ITERATION D: Automated Optuna Hyperparameter Optimization (Val-Only, SQLite + Pruner) ===
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name="geosense_real_v2",
        storage=f"sqlite:///{OPTUNA_DB}",
        load_if_exists=True,
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=5),
    )

    def _objective(trial: optuna.Trial):
        fus = trial.suggest_categorical("fusion", ["gated", "transformer", "cross_attn", "moe"])
        hd = trial.suggest_categorical("head", ["gru", "cnn_gru", "tcn", "ssm"])
        d_emb = trial.suggest_categorical("d", [32, 48, 64, 96])
        T_win = trial.suggest_categorical("T", [8, 10, 14] if use_v2 else [10])
        lr = trial.suggest_float("lr", 4e-4, 3.5e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
        drop = trial.suggest_float("modality_dropout", 0.10, 0.40)
        focal = trial.suggest_float("focal_gamma", 0.0, 1.5)
        bs = trial.suggest_categorical("batch_size", [128, 256, 512])

        rec, _ = _run_val_exp(
            f"optuna_t{trial.number:02d}_{fus}_{hd}", "IterD_Optuna",
            tr_use_map[T_win], va_use_map[T_win], mod_use, fus, hd,
            d=d_emb, lr=lr, wd=wd, dropout=drop, focal=focal, batch_size=bs, epochs=14, T=T_win, seed=0,
        )
        return rec["val_mean_ap"]

    n_done = len(study.trials)
    n_target = 16
    if n_done < n_target:
        study.optimize(_objective, n_trials=n_target - n_done)

    best_tr = study.best_trial
    bp = best_tr.params
    print(f"\n[Optuna Best Trial #{best_tr.number}] Val MeanAP={best_tr.value:.4f} params={bp}", flush=True)

    # Save Optuna trials CSV & figure
    trials_df = study.trials_dataframe()
    trials_df.to_csv(OUT_DIR / "optuna_trials.csv", index=False)

    # === ITERATION E: Focal Loss & Calibration Check on Best Architecture ===
    bT = bp.get("T", 10)
    rec_bce, mdl_bce = _run_val_exp(
        "iterE_focal0_bce", "IterE_LossCalib", tr_use_map[bT], va_use_map[bT], mod_use,
        bp["fusion"], bp["head"], d=bp["d"], lr=bp["lr"], wd=bp["weight_decay"],
        dropout=bp["modality_dropout"], focal=0.0, batch_size=bp["batch_size"], epochs=18, T=bT, seed=0,
    )
    rec_foc, _ = _run_val_exp(
        "iterE_focal15", "IterE_LossCalib", tr_use_map[bT], va_use_map[bT], mod_use,
        bp["fusion"], bp["head"], d=bp["d"], lr=bp["lr"], wd=bp["weight_decay"],
        dropout=bp["modality_dropout"], focal=1.5, batch_size=bp["batch_size"], epochs=18, T=bT, seed=0,
    )
    # Compare Platt vs Isotonic calibration ECE on Val (using mdl_bce raw logits)
    z_va = predict_logits(mdl_bce, va_use_map[bT], device=device)
    p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_va, -40, 40)))
    p_platt = predict_proba(mdl_bce, va_use_map[bT], device=device)
    m_v1 = ~np.isnan(va_use_map[bT]["y"][:, 1])
    iso = fit_isotonic(p_raw[m_v1, 1], va_use_map[bT]["y"][m_v1, 1])
    p_iso = iso.transform(p_raw[m_v1, 1])
    calib_comp = {
        "val_raw_ece_y1": round(ece(va_use_map[bT]["y"][m_v1, 1], p_raw[m_v1, 1]), 5),
        "val_platt_ece_y1": round(ece(va_use_map[bT]["y"][m_v1, 1], p_platt[m_v1, 1]), 5),
        "val_isotonic_ece_y1": round(ece(va_use_map[bT]["y"][m_v1, 1], p_iso), 5),
    }

    # === ITERATION F: Self-Supervised Masked Reconstruction Pretraining ===
    ssl_init = pretrain_ssl_masked_reconstruction(tr_use_map[bT], mod_use, bp["fusion"], bp["head"], bp["d"], device=device, epochs=8)
    rec_ssl, _ = _run_val_exp(
        "iterF_ssl_pretrained", "IterF_SSL", tr_use_map[bT], va_use_map[bT], mod_use,
        bp["fusion"], bp["head"], d=bp["d"], lr=bp["lr"], wd=bp["weight_decay"],
        dropout=bp["modality_dropout"], focal=bp["focal_gamma"], batch_size=bp["batch_size"], epochs=18, T=bT, seed=0, ssl_init=ssl_init,
    )

    # Save Experiment Registry
    pd.DataFrame(registry).to_csv(OUT_DIR / "experiment_registry.csv", index=False)

    # === FREEZE BEST CONFIGURATION BASED STRICTLY ON VALIDATION ===
    # Select top 3 models on validation: (1) V1 baseline gated+gru, (2) IterC best MoE/CrossAttn, (3) Optuna Champion
    te_arr_use = build_arrays(te_v2 if use_v2 else pd.read_pickle(SPLIT_V1 / "test_episodes.pkl"), mod_use, T=bT, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    te_scen_use = {sid: build_arrays(eps, mod_use, T=bT, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP) for sid, eps in te_by_scen.items()}

    # Retrain frozen Optuna winner across 3 seeds & evaluate ONCE on frozen test
    champ_seeds = []
    champ_seed0 = None
    champ_thrs0 = None
    for sd in (0, 1, 2):
        mdl = FusionTemporalModel({m: len(c) for m, c in mod_use.items()}, fusion=bp["fusion"], head=bp["head"], d=bp["d"], n_horizons=3)
        if rec_ssl["val_mean_ap"] > rec_bce["val_mean_ap"] and rec_ssl["val_mean_ap"] > best_tr.value:
            mdl.proj.load_state_dict(ssl_init["proj_state"])
            mdl.fusion.load_state_dict(ssl_init["fusion_state"])
            foc_use = bp["focal_gamma"]
        else:
            foc_use = 0.0 if rec_bce["val_mean_ap"] >= rec_foc["val_mean_ap"] else 1.5
        tcfg = TrainConfig(
            epochs=22, batch_size=bp["batch_size"], lr=bp["lr"], weight_decay=bp["weight_decay"],
            patience=6, modality_dropout=bp["modality_dropout"], seed=sd, use_amp=(device == "cuda"),
            use_scheduler=True, focal_gamma=foc_use,
        )
        ckpt_p = OUT_DIR / f"champion_s{sd}.pt"
        fit(mdl, tr_use_map[bT], va_use_map[bT], tcfg, ckpt_path=ckpt_p, device=device)
        p_va = predict_proba(mdl, va_use_map[bT], device=device)
        thrs = tune_val_thresholds(va_use_map[bT]["y"], p_va)
        p_te = predict_proba(mdl, te_arr_use, device=device)
        ev = eval_horizons(te_arr_use["y"], p_te, thresholds=thrs)
        ev["per_scenario"] = {
            f"s{sid}": eval_horizons(d["y"], predict_proba(mdl, d, device=device), thresholds=thrs)
            for sid, d in te_scen_use.items()
        }
        if sd == 0:
            champ_seed0 = mdl
            champ_thrs0 = thrs
            p_te0 = p_te
            export_model(mdl, OUT_DIR / "champion_exported", mod_use, extra={"T": bT, "optuna_params": bp}, T=bT)
        champ_seeds.append(ev)

    champ_agg = {}
    for hc in REAL_HORIZON_COLS:
        aps = [s[hc]["pr_auc"] for s in champ_seeds]
        aucs = [s[hc]["roc_auc"] for s in champ_seeds]
        f1s = [s[hc]["f1"] for s in champ_seeds]
        champ_agg[hc] = {
            "pr_auc_mean": round(float(np.mean(aps)), 4), "pr_auc_std": round(float(np.std(aps)), 4),
            "roc_auc_mean": round(float(np.mean(aucs)), 4), "roc_auc_std": round(float(np.std(aucs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4), "f1_std": round(float(np.std(f1s)), 4),
        }

    # Bootstrap 95% CI on frozen test y_1
    m_te1 = ~np.isnan(te_arr_use["y"][:, 1])
    boot_ci = bootstrap_ci(te_arr_use["y"][m_te1, 1].astype(int), p_te0[m_te1, 1], n_boot=300)

    # === ROBUSTNESS MATRIX ON FROZEN TEST (Missing Modalities + Gaussian Sensor Noise + Frame Drop) ===
    robustness = {}
    for case_name, drop_list in (
        ("clean_all_modalities", []),
        ("drop_vision", ["vision"]),
        ("drop_power", ["power"]),
        ("drop_gps", ["gps"]),
        ("drop_lidar_2d", ["lidar_2d"]),
        ("drop_vision_and_lidar2d", ["vision", "lidar_2d"]),
    ):
        d_sub = drop_modalities(te_arr_use, drop_list) if drop_list else te_arr_use
        pr = predict_proba(champ_seed0, d_sub, device=device)
        robustness[case_name] = eval_horizons(d_sub["y"], pr, thresholds=champ_thrs0)

    # Gaussian noise perturbation test (sigma = 0.5 & 1.0 z-score noise)
    rng_n = np.random.default_rng(99)
    for noise_std in (0.5, 1.0):
        noisy = {"x": {k: v + rng_n.normal(0.0, noise_std, size=v.shape).astype(np.float32) * te_arr_use["avail"][:, :, i : i + 1] for i, (k, v) in enumerate(te_arr_use["x"].items())},
                 "y": te_arr_use["y"], "meta": te_arr_use["meta"], "avail": te_arr_use["avail"], "names": te_arr_use["names"]}
        pr_n = predict_proba(champ_seed0, noisy, device=device)
        robustness[f"gaussian_noise_std_{noise_std}"] = eval_horizons(noisy["y"], pr_n, thresholds=champ_thrs0)

    # === HANDOFF SIMULATOR (Cost-Sensitive vs Fixed 0.5 vs Reliability-Aware Hysteresis vs Power Baseline) ===
    va_valid_ep = [ep for ep in va_v2 if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]
    te_valid_ep = [ep for ep in te_v2 if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]

    def _ep_risk_raw(ep):
        r = np.zeros(len(ep))
        d = _windows_all_frames(ep, mod_use, T=bT)
        r[bT - 1 :] = predict_proba(champ_seed0, d, device=device).max(axis=1)
        r[ep["blocked"].to_numpy() == 1] = 0.0
        return r

    def _ep_risk_rel(ep):
        raw = _ep_risk_raw(ep)
        rel = 0.6 + 0.4 * ep["cam_ok"].to_numpy(float)
        return reliability_aware_risk(raw, rel, ema_alpha=0.65, confirm_steps=2, enter_thr=0.35)

    cfg = HandoffConfig()
    def _agg_ho(eps, fn, thr):
        c = HandoffConfig(**{**cfg.__dict__, "risk_threshold": thr})
        per = [simulate_handoff(ep["t_sec"].to_numpy(), fn(ep), (ep["blocked"] == 1).to_numpy(), c) for ep in eps]
        keys = ("n_events", "n_success", "n_late", "n_missed", "n_triggers", "false_alarms", "reactive_outage_s", "proactive_outage_s")
        agg = {k: sum(r[k] for r in per) for k in keys}
        dur = sum(float(ep["t_sec"].iloc[-1] - ep["t_sec"].iloc[0]) for ep in eps) / 60.0
        agg["outage_reduction_pct"] = round(100.0 * (agg["reactive_outage_s"] - agg["proactive_outage_s"]) / max(agg["reactive_outage_s"], 1e-9), 2)
        agg["fa_per_min"] = round(agg["false_alarms"] / max(dur, 1e-9), 2)
        agg["success_rate"] = round(agg["n_success"] / max(agg["n_events"], 1), 4)
        return agg

    def _tune_ho(eps, fn):
        best = (-1e9, 0.5)
        for t in np.arange(0.15, 0.90, 0.05):
            c = HandoffConfig(**{**cfg.__dict__, "risk_threshold": float(t)})
            red = sum(simulate_handoff(ep["t_sec"].to_numpy(), fn(ep), (ep["blocked"] == 1).to_numpy(), c)["outage_reduction_s"] for ep in eps)
            if red > best[0]:
                best = (red, float(t))
        return best[1]

    raw_cache_v = {str(ep["episode_id"].iloc[0]): _ep_risk_raw(ep) for ep in va_valid_ep}
    raw_cache_t = {str(ep["episode_id"].iloc[0]): _ep_risk_raw(ep) for ep in te_valid_ep}
    rel_cache_v = {str(ep["episode_id"].iloc[0]): _ep_risk_rel(ep) for ep in va_valid_ep}
    rel_cache_t = {str(ep["episode_id"].iloc[0]): _ep_risk_rel(ep) for ep in te_valid_ep}

    thr_cost = _tune_ho(va_valid_ep, lambda ep: raw_cache_v[str(ep["episode_id"].iloc[0])])
    thr_rel = _tune_ho(va_valid_ep, lambda ep: rel_cache_v[str(ep["episode_id"].iloc[0])])
    thr_pwr = _tune_ho(va_valid_ep, lambda ep: 1.0 / (1.0 + np.exp(-np.clip(ep["pow_drop20"].to_numpy(float), -10, 10))))

    handoff_res = {
        "reactive_baseline": _agg_ho(te_valid_ep, lambda ep: np.zeros(len(ep)), 0.5),
        "power_threshold_rule": {"val_thr": thr_pwr, **_agg_ho(te_valid_ep, lambda ep: 1.0 / (1.0 + np.exp(-np.clip(ep["pow_drop20"].to_numpy(float), -10, 10))), thr_pwr)},
        "champion_fixed_0.50": {"val_thr": 0.5, **_agg_ho(te_valid_ep, lambda ep: raw_cache_t[str(ep["episode_id"].iloc[0])], 0.5)},
        "champion_cost_tuned": {"val_thr": thr_cost, **_agg_ho(te_valid_ep, lambda ep: raw_cache_t[str(ep["episode_id"].iloc[0])], thr_cost)},
        "champion_reliability_hysteresis": {"val_thr": thr_rel, **_agg_ho(te_valid_ep, lambda ep: rel_cache_t[str(ep["episode_id"].iloc[0])], thr_rel)},
        "oracle_upper_bound": _agg_ho(te_valid_ep, lambda ep: oracle_risk(ep["t_sec"].to_numpy(), (ep["blocked"] == 1).to_numpy(), 0.5), 0.5),
    }

    # Plots: Optuna Optimization History + Advanced Iteration Progress + Robustness Stress Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(trials_df["number"], trials_df["value"], "o-", label="Trial Val Mean PR-AUC")
    ax1.plot(trials_df["number"], trials_df["value"].cummax(), "--", lw=2, color="#ef4444", label="Best-so-far")
    ax1.set_xlabel("Optuna Trial #"); ax1.set_ylabel("Validation Mean PR-AUC")
    ax1.set_title("Optuna Validation-Only HPO Trajectory (16 Trials)")
    ax1.legend(); ax1.grid(alpha=0.3)

    rb_names = list(robustness.keys())
    rb_vals = [robustness[k]["y_1"]["pr_auc"] for k in rb_names]
    ax2.barh(rb_names, rb_vals, color="#0284c7", alpha=0.85)
    ax2.set_xlabel("Frozen Test PR-AUC @ 1.0 s"); ax2.set_title("Optuna Champion Stress-Test Robustness")
    ax2.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "optuna_and_robustness_v2.png", dpi=150); plt.close(fig)

    summary = {
        "device": device,
        "features_used": "v2" if use_v2 else "v1",
        "optuna_best_params": bp,
        "optuna_best_val_mean_ap": round(float(best_tr.value), 4),
        "calibration_comparison_val": calib_comp,
        "ssl_pretraining_val": {"elapsed_s": ssl_init["elapsed_s"], "val_mean_ap_ssl": rec_ssl["val_mean_ap"], "val_mean_ap_bce_scratch": rec_bce["val_mean_ap"]},
        "champion_frozen_test_3seed_summary": champ_agg,
        "champion_seed0_per_scenario": champ_seeds[0]["per_scenario"],
        "champion_y1_bootstrap_ci95": boot_ci,
        "robustness_stress_test": robustness,
        "handoff_strategies": handoff_res,
    }
    atomic_write_json(summary, OUT_DIR / "advanced_research_summary.json")
    print("\n=== FROZEN TEST CHAMPION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
