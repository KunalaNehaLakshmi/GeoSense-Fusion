"""Phases 7, 9, 10, 11, 12: Real-data training, multi-horizon evaluation, ablations, handoff simulation, and plots."""
from __future__ import annotations
import argparse, copy, io, json, sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig, oracle_risk, simulate_handoff
from geosense.models.baselines import histogram_gradient_boosting, logistic_baseline
from geosense.models.fusion_model import FusionTemporalModel, count_parameters
from geosense.models.trainer import (
    TrainConfig,
    _window_availability,
    build_arrays,
    drop_modalities,
    ece,
    export_model,
    fit,
    predict_proba,
)
from geosense.models.training import predict_probabilities as gru_predict_proba
from geosense.models.training import train_gru_classifier


T = 10
MOD_COLS = {
    "power": POWER_FEATS,
    "gps": GPS_FEATS,
    "lidar_2d": LIDAR_FEATS,
    "vision": VISION_FEATS,
}
AVAIL_COLS = {
    "power": "pwr_valid",
    "gps": "gps_ok",
    "lidar_2d": "lid_ok",
    "vision": "cam_ok",
}


def compute_full_metrics(y_true: np.ndarray, probs: np.ndarray, horizon_names=REAL_HORIZON_COLS, thresholds=None) -> dict:
    out = {}
    for h, name in enumerate(horizon_names):
        m = ~np.isnan(y_true[:, h])
        yy = y_true[m, h].astype(int)
        pp = np.clip(probs[m, h].astype(float), 1e-7, 1.0 - 1e-7)
        if len(yy) == 0 or len(np.unique(yy)) < 2:
            out[name] = {
                "n": int(m.sum()),
                "pos": int(yy.sum()) if len(yy) else 0,
                "status": "unavailable_single_class_or_empty",
            }
            continue
        thr = 0.5 if thresholds is None else float(thresholds[h])
        pred = (pp >= thr).astype(int)
        cm = confusion_matrix(yy, pred, labels=[0, 1])
        tn, fp, fn, tp = [int(x) for x in cm.ravel()]
        pr, rc, f1, _ = precision_recall_fscore_support(yy, pred, average="binary", zero_division=0)
        out[name] = {
            "n": int(m.sum()),
            "pos": int(yy.sum()),
            "pos_rate": float(yy.mean()),
            "threshold": thr,
            "accuracy": float(accuracy_score(yy, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(yy, pred)),
            "precision": float(pr),
            "recall": float(rc),
            "f1": float(f1),
            "roc_auc": float(roc_auc_score(yy, pp)),
            "pr_auc": float(average_precision_score(yy, pp)),
            "brier": float(brier_score_loss(yy, pp)),
            "ece": float(ece(yy, pp)),
            "fpr": float(fp / max(fp + tn, 1)),
            "fnr": float(fn / max(fn + tp, 1)),
            "confusion_matrix": cm.tolist(),
        }
    return out


def tune_f1_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> list[float]:
    thrs = []
    for h in range(y_val.shape[1]):
        m = ~np.isnan(y_val[:, h])
        yy = y_val[m, h].astype(int)
        pp = p_val[m, h]
        if len(np.unique(yy)) < 2:
            thrs.append(0.5)
            continue
        best_f1, best_t = -1.0, 0.5
        for t in np.linspace(0.05, 0.90, 18):
            _, _, f1, _ = precision_recall_fscore_support(yy, (pp >= t).astype(int), average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = float(f1), float(t)
        thrs.append(best_t)
    return thrs


def filter_episodes_by_modality(episodes: list[pd.DataFrame], required_avail_col: str | None) -> list[pd.DataFrame]:
    if not required_avail_col:
        return episodes
    return [ep for ep in episodes if float(ep[required_avail_col].mean()) > 0.5]


def build_bundle_arrays(episodes: list[pd.DataFrame], mod_names: list[str], T: int = T) -> dict:
    md = {m: MOD_COLS[m] for m in mod_names}
    return build_arrays(episodes, md, T=T, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_COLS)


def _flatten_window_end(data: dict, mod_names: list[str]) -> np.ndarray:
    # Last timestep + temporal mean across window per modality -> tabular feature matrix for classical baselines
    parts = []
    for m in mod_names:
        arr = data["x"][m]  # (N, T, D)
        parts.append(arr[:, -1, :])
        parts.append(arr.mean(axis=1))
    return np.hstack(parts)


def run_tabular_baselines(tr_eps, va_eps, te_eps, te_by_scen: dict[int, list[pd.DataFrame]], out_root: Path):
    results = {}
    full_mods = ["vision", "power", "gps", "lidar_2d"]
    tr = build_bundle_arrays(tr_eps, full_mods)
    va = build_bundle_arrays(va_eps, full_mods)
    te = build_bundle_arrays(te_eps, full_mods)

    # 1. Majority-class baseline
    y_tr = tr["y"]
    priors = [float(np.nanmean(y_tr[:, h])) for h in range(y_tr.shape[1])]
    p_maj_va = np.tile(np.array(priors, dtype=np.float32), (len(va["y"]), 1))
    p_maj_te = np.tile(np.array(priors, dtype=np.float32), (len(te["y"]), 1))
    exp_dir = out_root / "baseline_majority_class"
    exp_dir.mkdir(parents=True, exist_ok=True)
    m_maj = {"overall": compute_full_metrics(te["y"], p_maj_te), "per_scenario": {}}
    for sid, eps in te_by_scen.items():
        tes = build_bundle_arrays(eps, full_mods)
        m_maj["per_scenario"][f"s{sid}"] = compute_full_metrics(tes["y"], np.tile(np.array(priors, dtype=np.float32), (len(tes["y"]), 1)))
    (exp_dir / "config.yaml").write_text(yaml.safe_dump({"model": "majority_class", "priors": priors}), encoding="utf-8")
    atomic_write_json(m_maj, exp_dir / "metrics.json")
    results["baseline_majority_class"] = m_maj

    # 2. Persistence baseline (using normalized power drop at last frame -> sigmoid)
    def _persist_probs(data):
        idx_drop = POWER_FEATS.index("pow_drop20")
        score = data["x"]["power"][:, -1, idx_drop]
        p = 1.0 / (1.0 + np.exp(-np.clip(score, -10.0, 10.0)))
        return np.tile(p[:, None], (1, 3)).astype(np.float32)

    p_per_va = _persist_probs(va)
    thrs_per = tune_f1_thresholds(va["y"], p_per_va)
    p_per_te = _persist_probs(te)
    exp_dir = out_root / "baseline_persistence_powdrop"
    exp_dir.mkdir(parents=True, exist_ok=True)
    m_per = {"overall": compute_full_metrics(te["y"], p_per_te, thresholds=thrs_per), "per_scenario": {}}
    for sid, eps in te_by_scen.items():
        tes = build_bundle_arrays(eps, full_mods)
        m_per["per_scenario"][f"s{sid}"] = compute_full_metrics(tes["y"], _persist_probs(tes), thresholds=thrs_per)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump({"model": "persistence_pow_drop", "thresholds": thrs_per}), encoding="utf-8")
    atomic_write_json(m_per, exp_dir / "metrics.json")
    results["baseline_persistence_powdrop"] = m_per

    # 3. Classical sklearn baselines (LogisticRegression & HistGradientBoosting)
    subsets = {
        "power": ["power"],
        "vision": ["vision"],
        "multimodal": full_mods,
    }
    for sub_name, mods in subsets.items():
        Xtr = _flatten_window_end(tr, mods)
        Xva = _flatten_window_end(va, mods)
        Xte = _flatten_window_end(te, mods)
        for cls_name, builder in (("logistic", logistic_baseline), ("histgb", histogram_gradient_boosting)):
            tag = f"baseline_{cls_name}_{sub_name}"
            exp_dir = out_root / tag
            exp_dir.mkdir(parents=True, exist_ok=True)
            p_va_cols, p_te_cols = [], []
            scen_cols = {sid: [] for sid in te_by_scen}
            models_h = []
            for h in range(len(REAL_HORIZON_COLS)):
                mtr = ~np.isnan(tr["y"][:, h])
                clf = builder(seed=42)
                clf.fit(Xtr[mtr], tr["y"][mtr, h].astype(int))
                models_h.append(clf)
                p_va_cols.append(clf.predict_proba(Xva)[:, 1])
                p_te_cols.append(clf.predict_proba(Xte)[:, 1])
                for sid, eps in te_by_scen.items():
                    Xts = _flatten_window_end(build_bundle_arrays(eps, mods), mods)
                    scen_cols[sid].append(clf.predict_proba(Xts)[:, 1])
            p_va = np.column_stack(p_va_cols)
            p_te = np.column_stack(p_te_cols)
            thrs = tune_f1_thresholds(va["y"], p_va)
            met = {"overall": compute_full_metrics(te["y"], p_te, thresholds=thrs), "per_scenario": {}}
            for sid, eps in te_by_scen.items():
                tes = build_bundle_arrays(eps, mods)
                met["per_scenario"][f"s{sid}"] = compute_full_metrics(tes["y"], np.column_stack(scen_cols[sid]), thresholds=thrs)
            (exp_dir / "config.yaml").write_text(yaml.safe_dump({"model": cls_name, "modalities": mods, "thresholds": thrs}), encoding="utf-8")
            atomic_write_json(met, exp_dir / "metrics.json")
            results[tag] = met
            print(f"[baseline] {tag:30s} | y_1 AP={met['overall']['y_1'].get('ap', met['overall']['y_1'].get('pr_auc')):.4f} AUROC={met['overall']['y_1'].get('roc_auc'):.4f}", flush=True)
    return results


def run_single_horizon_gru_legacy(tr_eps, va_eps, te_eps, out_root: Path, epochs: int = 20, batch_size: int = 256):
    """Train existing `models/gru.py::GRUBlockageClassifier` on y_1 (1.0 s) real data."""
    full_mods = ["vision", "power", "gps", "lidar_2d"]
    tr = build_bundle_arrays(tr_eps, full_mods)
    va = build_bundle_arrays(va_eps, full_mods)
    te = build_bundle_arrays(te_eps, full_mods)
    Xtr = np.concatenate([tr["x"][m] for m in full_mods], axis=-1)
    Xva = np.concatenate([va["x"][m] for m in full_mods], axis=-1)
    Xte = np.concatenate([te["x"][m] for m in full_mods], axis=-1)
    h_idx = REAL_HORIZON_COLS.index("y_1")
    mtr = ~np.isnan(tr["y"][:, h_idx])
    mva = ~np.isnan(va["y"][:, h_idx])
    mte = ~np.isnan(te["y"][:, h_idx])
    exp_dir = out_root / "legacy_gru_y1"
    exp_dir.mkdir(parents=True, exist_ok=True)
    model, hist, dev = train_gru_classifier(
        Xtr[mtr], tr["y"][mtr, h_idx],
        Xva[mva], va["y"][mva, h_idx],
        hidden_size=64, num_layers=1, dropout=0.1,
        batch_size=batch_size, max_epochs=epochs, patience=6, seed=42,
        checkpoint_path=exp_dir / "best_model.pt", resume=True,
    )
    p_va = gru_predict_proba(model, Xva[mva], batch_size=512, device=dev)
    p_te = gru_predict_proba(model, Xte[mte], batch_size=512, device=dev)
    thrs = tune_f1_thresholds(va["y"][mva, h_idx:h_idx + 1], p_va[:, None])
    met = compute_full_metrics(te["y"][mte, h_idx:h_idx + 1], p_te[:, None], horizon_names=("y_1",), thresholds=thrs)
    pd.DataFrame(hist).to_csv(exp_dir / "training_log.csv", index=False)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump({"model": "GRUBlockageClassifier", "horizon": "y_1", "epochs": epochs, "batch_size": batch_size, "device": dev}), encoding="utf-8")
    atomic_write_json(met, exp_dir / "metrics.json")
    print(f"[legacy GRU] y_1 PR-AUC={met['y_1']['pr_auc']:.4f} AUROC={met['y_1']['roc_auc']:.4f}", flush=True)
    return met


def _windows_all_frames_real(df: pd.DataFrame, mod_names: list[str], T: int = T) -> dict:
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(df) - T + 1
    md = {m: MOD_COLS[m] for m in mod_names}
    av = _window_availability(df, md, AVAIL_COLS, T, None)
    xs = {
        m: sliding_window_view(df[cols].to_numpy(np.float32), T, axis=0).transpose(0, 2, 1) * av[:, :, j:j + 1]
        for j, (m, cols) in enumerate(md.items())
    }
    return {"x": xs, "y": np.full((n, len(REAL_HORIZON_COLS)), np.nan, np.float32), "avail": av, "names": list(md)}


def _episode_risk_series(model, ep_df: pd.DataFrame, mod_names: list[str], device: str = "cpu", drop=()) -> np.ndarray:
    r = np.zeros(len(ep_df), dtype=float)
    if len(ep_df) < T:
        return r
    d = _windows_all_frames_real(ep_df, mod_names, T=T)
    if drop:
        d = drop_modalities(d, drop)
    p = predict_proba(model, d, device=device, batch_size=512)
    r[T - 1:] = p.max(axis=1)
    r[ep_df["blocked"].to_numpy() == 1] = 0.0
    return r


def run_handoff_real(val_eps, test_eps, trained_models: dict, out_root: Path):
    cfg = HandoffConfig()
    # Filter episodes that have strictly increasing timestamps
    val_valid = [ep for ep in val_eps if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]
    test_valid = [ep for ep in test_eps if len(ep) > 30 and ep["t_sec"].notna().all() and np.all(np.diff(ep["t_sec"].to_numpy()) > 0)]

    def _agg(eps, risk_fn, c: HandoffConfig):
        per = [simulate_handoff(ep["t_sec"].to_numpy(), risk_fn(ep), (ep["blocked"] == 1).to_numpy(), c) for ep in eps]
        keys = ("n_events", "n_success", "n_late", "n_missed", "n_censored", "n_triggers", "false_alarms", "reactive_outage_s", "proactive_outage_s")
        agg = {k: sum(r[k] for r in per) for k in keys}
        dur_min = sum(float(ep["t_sec"].iloc[-1] - ep["t_sec"].iloc[0]) for ep in eps) / 60.0
        agg["minutes"] = dur_min
        agg["outage_reduction_pct"] = 100.0 * (agg["reactive_outage_s"] - agg["proactive_outage_s"]) / max(agg["reactive_outage_s"], 1e-9)
        agg["false_alarms_per_min"] = agg["false_alarms"] / max(dur_min, 1e-9)
        agg["success_rate"] = agg["n_success"] / max(agg["n_events"], 1)
        agg["missed_rate"] = agg["n_missed"] / max(agg["n_events"], 1)
        return agg

    def _tune(eps, risk_fn):
        best = (-1e9, 0.5)
        for thr in np.arange(0.10, 0.96, 0.05):
            c = HandoffConfig(**{**cfg.__dict__, "risk_threshold": float(thr)})
            red = sum(simulate_handoff(ep["t_sec"].to_numpy(), risk_fn(ep), (ep["blocked"] == 1).to_numpy(), c)["outage_reduction_s"] for ep in eps)
            if red > best[0]:
                best = (red, float(thr))
        return best[1]

    def _tune_budget(eps, risk_fn, max_fa_per_min: float):
        dur_min = sum(float(ep["t_sec"].iloc[-1] - ep["t_sec"].iloc[0]) for ep in eps) / 60.0
        for thr in np.arange(0.10, 1.00, 0.02):
            c = HandoffConfig(**{**cfg.__dict__, "risk_threshold": float(thr)})
            fa = sum(simulate_handoff(ep["t_sec"].to_numpy(), risk_fn(ep), (ep["blocked"] == 1).to_numpy(), c)["false_alarms"] for ep in eps)
            if fa / max(dur_min, 1e-9) <= max_fa_per_min:
                return float(thr), True
        return 1.0, False

    strategies = {
        "reactive_baseline": lambda ep: np.zeros(len(ep)),
        "power_drop_rule": lambda ep: 1.0 / (1.0 + np.exp(-np.clip(ep["pow_drop20"].to_numpy(float), -10.0, 10.0))),
        "oracle_upper_bound": lambda ep: oracle_risk(ep["t_sec"].to_numpy(), (ep["blocked"] == 1).to_numpy(), 0.5),
    }
    for name, (model, mods, dev) in trained_models.items():
        cache = {}
        def _mk(m_=model, ms_=mods, dv_=dev, c_=cache):
            def fn(ep):
                k = str(ep["episode_id"].iloc[0])
                if k not in c_:
                    c_[k] = _episode_risk_series(m_, ep, ms_, device=dv_)
                return c_[k]
            return fn
        strategies[name] = _mk()

    ho_res = {"config": cfg.__dict__, "cost_tuned": {}, "fa_budget_6_per_min": {}}
    for sname, fn in strategies.items():
        thr = 0.5 if sname in ("reactive_baseline", "oracle_upper_bound") else _tune(val_valid, fn)
        c = HandoffConfig(**{**cfg.__dict__, "risk_threshold": thr})
        ho_res["cost_tuned"][sname] = {"threshold": thr, "test": _agg(test_valid, fn, c)}

        if sname != "reactive_baseline":
            thr_b, met = (1.0, True) if sname == "oracle_upper_bound" else _tune_budget(val_valid, fn, 6.0)
            cb = HandoffConfig(**{**cfg.__dict__, "risk_threshold": thr_b})
            ho_res["fa_budget_6_per_min"][sname] = {"threshold": thr_b, "budget_met_on_val": met, "test": _agg(test_valid, fn, cb)}

    atomic_write_json(ho_res, out_root / "handoff_simulation.json")
    print("[handoff] simulation completed -> handoff_simulation.json", flush=True)
    return ho_res


def make_plots(summary: dict, curves: dict, out_fig_dir: Path):
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    # 1. Model PR-AUC comparison across horizons
    names = []
    h05, h10, h20 = [], [], []
    for k, v in summary["models"].items():
        ov = v["overall"]
        if "pr_auc" in ov.get("y_1", {}):
            names.append(k)
            h05.append(ov["y_0.5"].get("pr_auc", 0.0))
            h10.append(ov["y_1"].get("pr_auc", 0.0))
            h20.append(ov["y_2"].get("pr_auc", 0.0))
    if names:
        x = np.arange(len(names))
        w = 0.26
        fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.8), 5))
        ax.bar(x - w, h05, w, label="0.5 s")
        ax.bar(x, h10, w, label="1.0 s")
        ax.bar(x + w, h20, w, label="2.0 s")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("PR-AUC (Average Precision)")
        ax.set_title("Real DeepSense6G Unseen-Scenario Test PR-AUC by Horizon")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_fig_dir / "real_model_pr_auc_comparison.png", dpi=150)
        plt.close(fig)

    # 2. PR & ROC curves for key models at 1.0 s
    if curves:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for k, (yy, pp) in curves.items():
            prec, rec, _ = precision_recall_curve(yy, pp)
            fpr, tpr, _ = roc_curve(yy, pp)
            ap = average_precision_score(yy, pp)
            auc = roc_auc_score(yy, pp)
            ax1.plot(rec, prec, label=f"{k} (AP={ap:.3f})")
            ax2.plot(fpr, tpr, label=f"{k} (AUC={auc:.3f})")
        ax1.set_xlabel("Recall"); ax1.set_ylabel("Precision"); ax1.set_title("Precision-Recall (1.0 s Horizon)"); ax1.legend(fontsize=7); ax1.grid(alpha=0.3)
        ax2.set_xlabel("FPR"); ax2.set_ylabel("TPR"); ax2.set_title("ROC Curve (1.0 s Horizon)"); ax2.legend(fontsize=7); ax2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_fig_dir / "real_pr_roc_curves_1s.png", dpi=150)
        plt.close(fig)

    # 3. Missing modality robustness
    mm = summary.get("missing_modality_ablation", {})
    if mm:
        drops = list(next(iter(mm.values())).keys())
        mnames = list(mm.keys())
        x = np.arange(len(drops))
        w = 0.8 / max(len(mnames), 1)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for i, mn in enumerate(mnames):
            vals = [mm[mn][d]["y_1"]["pr_auc"] for d in drops]
            ax.bar(x + (i - (len(mnames) - 1) / 2) * w, vals, w, label=mn)
        ax.set_xticks(x); ax.set_xticklabels(drops, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("PR-AUC @ 1.0 s"); ax.set_title("Missing-Modality Robustness on Unseen Test Scenarios")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_fig_dir / "real_missing_modality_robustness.png", dpi=150)
        plt.close(fig)


def run_suite(bundle_name: str, epochs: int = 20, batch_size: int = 256, seeds: tuple[int, ...] = (0, 1, 2)):
    bundle_dir = Path("data/splits/real_data") / bundle_name
    out_root = Path("results/real_data") / bundle_name
    out_root.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== Running Real-Data Benchmark [{bundle_name}] on {device} ===", flush=True)

    tr_eps = pd.read_pickle(bundle_dir / "train_episodes.pkl")
    va_eps = pd.read_pickle(bundle_dir / "val_episodes.pkl")
    te_eps = pd.read_pickle(bundle_dir / "test_episodes.pkl")

    te_by_scen = {}
    for ep in te_eps:
        sid = int(ep["scenario_id"].iloc[0])
        te_by_scen.setdefault(sid, []).append(ep)

    summary = {"bundle": bundle_name, "device": device, "epochs": epochs, "batch_size": batch_size, "seeds": list(seeds), "models": {}, "multi_seed": {}}

    if bundle_name == "multimodal_6_scenarios":
        summary["models"].update(run_tabular_baselines(tr_eps, va_eps, te_eps, te_by_scen, out_root))
        run_single_horizon_gru_legacy(tr_eps, va_eps, te_eps, out_root, epochs=epochs, batch_size=batch_size)

        configs = {
            "power_gru": (["power"], "concat", "gru", False),
            "vision_gru": (["vision"], "concat", "gru", False),
            "gps_gru": (["gps"], "concat", "gru", False),
            "lidar2d_gru": (["lidar_2d"], "concat", "gru", False),
            "vision_power_gru": (["vision", "power"], "concat", "gru", False),
            "vision_power_gps_gru": (["vision", "power", "gps"], "concat", "gru", False),
            "full_concat_gru": (["vision", "power", "gps", "lidar_2d"], "concat", "gru", True),
            "full_gated_gru": (["vision", "power", "gps", "lidar_2d"], "gated", "gru", True),
            "full_transformer_gru": (["vision", "power", "gps", "lidar_2d"], "transformer", "gru", True),
            "full_transformer_cnnlstm": (["vision", "power", "gps", "lidar_2d"], "transformer", "cnn_lstm", True),
            "full_transformer_ssm": (["vision", "power", "gps", "lidar_2d"], "transformer", "ssm", True),
        }
    else:
        configs = {
            "all11_power_gru": (["power"], "concat", "gru", False),
            "all11_sensor_concat_gru": (["power", "gps", "lidar_2d"], "concat", "gru", False),
            "all11_sensor_gated_gru": (["power", "gps", "lidar_2d"], "gated", "gru", False),
            "all11_sensor_transformer_gru": (["power", "gps", "lidar_2d"], "transformer", "gru", False),
        }

    seed0_models = {}
    pr_curves = {}
    te_cache = {}
    va_cache = {}

    for name, (mods, fusion, head, multi_seed) in configs.items():
        # For lidar2d_gru, filter to Group B scenarios where LiDAR exists
        if mods == ["lidar_2d"]:
            tr_use = filter_episodes_by_modality(tr_eps, "lid_ok")
            va_use = filter_episodes_by_modality(va_eps, "lid_ok")
            te_use = filter_episodes_by_modality(te_eps, "lid_ok")
            te_scen_use = {sid: eps for sid, eps in te_by_scen.items() if float(pd.concat(eps)["lid_ok"].mean()) > 0.5}
        else:
            tr_use, va_use, te_use, te_scen_use = tr_eps, va_eps, te_eps, te_by_scen

        tr_d = build_bundle_arrays(tr_use, mods)
        key_mod = tuple(mods)
        if mods == ["lidar_2d"]:
            va_d = build_bundle_arrays(va_use, mods)
            te_d = build_bundle_arrays(te_use, mods)
        else:
            if key_mod not in va_cache:
                va_cache[key_mod] = build_bundle_arrays(va_use, mods)
                te_cache[key_mod] = build_bundle_arrays(te_use, mods)
            va_d, te_d = va_cache[key_mod], te_cache[key_mod]

        run_seeds = seeds if multi_seed else seeds[:1]
        seed_metrics = []
        for sd in run_seeds:
            t0 = time.perf_counter()
            exp_name = f"{name}_s{sd}"
            exp_dir = out_root / exp_name
            exp_dir.mkdir(parents=True, exist_ok=True)

            model = FusionTemporalModel({m: len(MOD_COLS[m]) for m in mods}, fusion=fusion, head=head, d=48, n_horizons=len(REAL_HORIZON_COLS))
            tcfg = TrainConfig(
                epochs=epochs,
                batch_size=batch_size,
                lr=1.5e-3,
                weight_decay=1e-4,
                patience=6,
                modality_dropout=0.25 if len(mods) > 1 else 0.0,
                seed=sd,
                use_amp=(device == "cuda"),
                use_scheduler=True,
            )
            ckpt_best = exp_dir / "best_model.pt"
            hist = fit(model, tr_d, va_d, tcfg, ckpt_path=ckpt_best, device=device, log=lambda s: print(f"  [{exp_name}] {s}", flush=True))
            # Save final model state too
            buf = io.BytesIO()
            torch.save({"model": model.state_dict(), "calibration": getattr(model, "calibration", None)}, buf)
            atomic_write_bytes(buf.getvalue(), exp_dir / "final_model.pt")
            export_model(model, exp_dir / "exported", {m: MOD_COLS[m] for m in mods}, extra={"T": T, "horizons": list(REAL_HORIZON_COLS)}, T=T)

            p_va = predict_proba(model, va_d, device=device, batch_size=512)
            thrs = tune_f1_thresholds(va_d["y"], p_va)
            p_te = predict_proba(model, te_d, device=device, batch_size=512)

            ov_met = compute_full_metrics(te_d["y"], p_te, thresholds=thrs)
            scen_met = {}
            for sid, eps in te_scen_use.items():
                tes = build_bundle_arrays(eps, mods)
                p_s = predict_proba(model, tes, device=device, batch_size=512)
                scen_met[f"s{sid}"] = compute_full_metrics(tes["y"], p_s, thresholds=thrs)

            elapsed = round(time.perf_counter() - t0, 2)
            met = {"params": count_parameters(model), "elapsed_s": elapsed, "overall": ov_met, "per_scenario": scen_met}
            seed_metrics.append(met)

            # Save per-experiment required artifacts
            (exp_dir / "config.yaml").write_text(
                yaml.safe_dump({
                    "experiment": exp_name,
                    "bundle": bundle_name,
                    "modalities": mods,
                    "fusion": fusion,
                    "head": head,
                    "seed": sd,
                    "train_config": tcfg.__dict__,
                    "thresholds": thrs,
                    "device": device,
                }),
                encoding="utf-8",
            )
            pd.DataFrame(hist).to_csv(exp_dir / "training_log.csv", index=False)
            atomic_write_json(met, exp_dir / "metrics.json")
            rep_lines = [
                f"# Evaluation Report: `{exp_name}`",
                "",
                f"- **Modalities:** `{mods}` | **Fusion:** `{fusion}` | **Head:** `{head}` | **Params:** `{met['params']:,}` | **Elapsed:** `{elapsed}s`",
                "",
                "| Scope | Horizon | N | Pos | PR-AUC | ROC-AUC | F1 | BalAcc | Prec | Rec | ECE | Brier |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for scope, hm in [("overall", ov_met), *[(f"s{sid}", scen_met[f"s{sid}"]) for sid in te_scen_use]]:
                for hc in REAL_HORIZON_COLS:
                    r = hm[hc]
                    if "pr_auc" in r:
                        rep_lines.append(
                            f"| {scope} | {hc} | {r['n']:,} | {r['pos']:,} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | "
                            f"{r['f1']:.4f} | {r['balanced_accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['ece']:.4f} | {r['brier']:.4f} |"
                        )
            (exp_dir / "evaluation_report.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

            if sd == run_seeds[0]:
                summary["models"][name] = met
                seed0_models[name] = (model, mods, device)
                m1 = ~np.isnan(te_d["y"][:, 1])
                if len(np.unique(te_d["y"][m1, 1])) > 1:
                    pr_curves[name] = (te_d["y"][m1, 1].astype(int), p_te[m1, 1])

            print(
                f"[eval] {exp_name:28s} | y0.5 AP={ov_met['y_0.5'].get('pr_auc', float('nan')):.4f} | "
                f"y1.0 AP={ov_met['y_1'].get('pr_auc', float('nan')):.4f} AUC={ov_met['y_1'].get('roc_auc', float('nan')):.4f} | "
                f"y2.0 AP={ov_met['y_2'].get('pr_auc', float('nan')):.4f} ({elapsed:.1f}s)",
                flush=True,
            )

        if len(seed_metrics) > 1:
            agg = {}
            for hc in REAL_HORIZON_COLS:
                aps = [sm["overall"][hc]["pr_auc"] for sm in seed_metrics if "pr_auc" in sm["overall"][hc]]
                aucs = [sm["overall"][hc]["roc_auc"] for sm in seed_metrics if "roc_auc" in sm["overall"][hc]]
                f1s = [sm["overall"][hc]["f1"] for sm in seed_metrics if "f1" in sm["overall"][hc]]
                agg[hc] = {
                    "n_seeds": len(aps),
                    "pr_auc_mean": float(np.mean(aps)), "pr_auc_std": float(np.std(aps)),
                    "roc_auc_mean": float(np.mean(aucs)), "roc_auc_std": float(np.std(aucs)),
                    "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
                }
            summary["multi_seed"][name] = agg

    # Missing-modality robustness & Handoff simulation on multimodal_6_scenarios
    if bundle_name == "multimodal_6_scenarios":
        full_mods = ["vision", "power", "gps", "lidar_2d"]
        te_full = build_bundle_arrays(te_eps, full_mods)
        drops = {
            "all_present": [],
            "drop_vision": ["vision"],
            "drop_power": ["power"],
            "drop_gps": ["gps"],
            "drop_lidar_2d": ["lidar_2d"],
            "drop_vision+lidar": ["vision", "lidar_2d"],
        }
        mm_res = {}
        for mn in ("full_concat_gru", "full_gated_gru", "full_transformer_gru", "full_transformer_cnnlstm", "full_transformer_ssm"):
            if mn not in seed0_models:
                continue
            mdl, _, dv = seed0_models[mn]
            mm_res[mn] = {}
            for dname, dlist in drops.items():
                d_drop = drop_modalities(te_full, dlist) if dlist else te_full
                p_d = predict_proba(mdl, d_drop, device=dv, batch_size=512)
                mm_res[mn][dname] = compute_full_metrics(te_full["y"], p_d)
        summary["missing_modality_ablation"] = mm_res

        ho_pick = {k: seed0_models[k] for k in ("power_gru", "vision_gru", "full_concat_gru", "full_gated_gru", "full_transformer_gru", "full_transformer_ssm") if k in seed0_models}
        summary["handoff"] = run_handoff_real(va_eps, te_eps, ho_pick, out_root)
        make_plots(summary, pr_curves, Path("results/figures"))

    atomic_write_json(summary, out_root / "benchmark_summary.json")
    print(f"Saved {out_root / 'benchmark_summary.json'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundles", nargs="+", default=["multimodal_6_scenarios", "all_11_scenarios_sensor"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()

    for b in args.bundles:
        run_suite(b, epochs=args.epochs, batch_size=args.batch_size, seeds=tuple(args.seeds))


if __name__ == "__main__":
    main()
