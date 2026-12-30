"""Phase 0.6: Scenario/Session Shortcut Probe & Brightness/Contrast/Sharpness Ablation."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.evaluation.blockage_metrics import (
    block_bootstrap_ci,
    classification_summary,
    paired_block_bootstrap_diff,
    tune_threshold_val,
)
from geosense.experiments.ledger import append_ledger_row
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.trainer import TrainConfig, build_arrays, fit, predict_proba

ROOT = Path(__file__).resolve().parents[1]
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
OUT_DIR = ROOT / "results/real_data/phase0"
LEDGER = ROOT / "results/experiment_ledger.csv"

QUALITY_IMG_COLS = ["vis_brightness", "vis_contrast", "vis_sharpness"]
POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}
T_WIN = 10


def _probe_session_predictability() -> dict:
    """Measure how strongly raw/normalized inputs predict episode/session ID across all 6 MM6 scenarios."""
    dfs = []
    for name in ("train_episodes.pkl", "val_episodes.pkl", "test_episodes.pkl"):
        eps = pd.read_pickle(SPLIT_V2 / name)
        for ep in eps:
            g = ep[["episode_id", "scenario_id"] + VISION_V2 + POWER_V2].iloc[::10].copy()
            dfs.append(g)
    all_df = pd.concat(dfs, ignore_index=True).dropna()
    # Episode ID prediction via chronological block-held-out (first 70% vs last 30% of each episode)
    tr_idx, te_idx = [], []
    for eid, grp in all_df.groupby("episode_id", sort=False):
        idx = grp.index.to_numpy()
        cut = int(0.7 * len(idx))
        tr_idx.append(idx[:cut]); te_idx.append(idx[cut:])
    tr_i = np.concatenate(tr_idx); te_i = np.concatenate(te_idx)

    y_ep_tr = all_df.loc[tr_i, "episode_id"].to_numpy()
    y_ep_te = all_df.loc[te_i, "episode_id"].to_numpy()
    y_sc_tr = all_df.loc[tr_i, "scenario_id"].to_numpy()
    y_sc_te = all_df.loc[te_i, "scenario_id"].to_numpy()

    vision_no_qual = [c for c in VISION_V2 if c not in QUALITY_IMG_COLS]
    sets = {
        "only_img_quality_3": QUALITY_IMG_COLS,
        "vision_no_quality": vision_no_qual,
        "vision_all": VISION_V2,
        "vision_plus_power": VISION_V2 + POWER_V2,
    }
    probes = {}
    n_ep = all_df["episode_id"].nunique()
    n_sc = all_df["scenario_id"].nunique()
    for sname, cols in sets.items():
        X_tr = all_df.loc[tr_i, cols].to_numpy(np.float32)
        X_te = all_df.loc[te_i, cols].to_numpy(np.float32)
        clf_ep = LogisticRegression(max_iter=500, C=1.0).fit(X_tr, y_ep_tr)
        clf_sc = LogisticRegression(max_iter=500, C=1.0).fit(X_tr, y_sc_tr)
        probes[sname] = {
            "n_features": len(cols),
            "episode_id_acc_chronological_holdout": round(float(accuracy_score(y_ep_te, clf_ep.predict(X_te))), 4),
            "episode_chance_acc": round(1.0 / n_ep, 4),
            "scenario_id_acc_chronological_holdout": round(float(accuracy_score(y_sc_te, clf_sc.predict(X_te))), 4),
            "scenario_chance_acc": round(1.0 / n_sc, 4),
        }
    return {"n_sampled_rows": int(len(all_df)), "n_episodes": int(n_ep), "n_scenarios": int(n_sc), "probes": probes}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True

    probe_res = _probe_session_predictability()
    print("=== PHASE 0.6 PROBE: SESSION/SCENARIO PREDICTABILITY ===")
    print(json.dumps(probe_res, indent=2), flush=True)

    tr_eps = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_eps = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_eps = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")

    mod_with = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
    mod_no_bcs = {**mod_with, "vision": [c for c in VISION_V2 if c not in QUALITY_IMG_COLS]}

    results = {"session_probes": probe_res, "ablation_3seed": {}}
    probs_cache = {"with_bcs": {"val": [], "test": []}, "no_bcs": {"val": [], "test": []}}
    va_ref = te_ref = None

    for tag, md in (("with_bcs", mod_with), ("no_bcs", mod_no_bcs)):
        tr_d = build_arrays(tr_eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        va_d = build_arrays(va_eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        te_d = build_arrays(te_eps, md, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        va_ref, te_ref = va_d, te_d
        dims = {m: len(c) for m, c in md.items()}
        runs = []
        for sd in (0, 1, 2):
            t0 = time.perf_counter()
            torch.manual_seed(sd); np.random.default_rng(sd)
            mdl = FusionTemporalModel(dims, fusion="gated", head="tcn", d=48, n_horizons=3)
            cfg = TrainConfig(epochs=14, batch_size=256, lr=1.5e-3, weight_decay=1e-4, patience=4,
                              modality_dropout=0.25, seed=sd, use_amp=(device == "cuda"), use_scheduler=True)
            fit(mdl, tr_d, va_d, cfg, ckpt_path=None, device=device)
            pv = predict_proba(mdl, va_d, device=device, batch_size=512)
            pt = predict_proba(mdl, te_d, device=device, batch_size=512)
            thr1 = tune_threshold_val(va_d["y"][:, 1], pv[:, 1])
            vm = classification_summary(va_d["y"][:, 1], pv[:, 1], threshold=thr1)
            tm = classification_summary(te_d["y"][:, 1], pt[:, 1], threshold=thr1)
            probs_cache[tag]["val"].append(pv[:, 1])
            probs_cache[tag]["test"].append(pt[:, 1])
            runs.append({"seed": sd, "val_y1": vm, "test_y1": tm, "elapsed_s": round(time.perf_counter() - t0, 2)})
            append_ledger_row(
                LEDGER, f"phase0_6_shortcut_{tag}_s{sd}", {"variant": tag, "vis_dim": len(md["vision"])}, sd, "mm6_v2",
                {"val_y1_pr": vm["pr_auc"], "test_y1_pr": tm["pr_auc"]},
                notes=f"Phase 0.6 brightness/contrast/sharpness ablation ({tag})", repo_root=ROOT,
            )
            print(f"[Shortcut {tag:8s} s{sd}] Val y1={vm['pr_auc']:.4f} | Test y1={tm['pr_auc']:.4f}", flush=True)

        results["ablation_3seed"][tag] = {
            "val_y1_mean": round(float(np.mean([r["val_y1"]["pr_auc"] for r in runs])), 4),
            "val_y1_std": round(float(np.std([r["val_y1"]["pr_auc"] for r in runs])), 4),
            "test_y1_mean": round(float(np.mean([r["test_y1"]["pr_auc"] for r in runs])), 4),
            "test_y1_std": round(float(np.std([r["test_y1"]["pr_auc"] for r in runs])), 4),
            "runs": runs,
        }

    # Paired difference (no_bcs - with_bcs) on Val and Test
    va_diff = paired_block_bootstrap_diff(
        va_ref["y"][:, 1], np.mean(probs_cache["no_bcs"]["val"], axis=0), np.mean(probs_cache["with_bcs"]["val"], axis=0),
        episode_ids=va_ref["meta"][:, 0], n_blocks=20, n_boot=400, seed=42,
    )
    te_diff = paired_block_bootstrap_diff(
        te_ref["y"][:, 1], np.mean(probs_cache["no_bcs"]["test"], axis=0), np.mean(probs_cache["with_bcs"]["test"], axis=0),
        episode_ids=te_ref["meta"][:, 0], n_blocks=20, n_boot=400, seed=42,
    )
    results["paired_diff_no_bcs_minus_with_bcs"] = {"val": va_diff, "test": te_diff}
    atomic_write_json(results, OUT_DIR / "shortcut_audit.json")
    print("Paired diff no_bcs - with_bcs:", results["paired_diff_no_bcs_minus_with_bcs"])


if __name__ == "__main__":
    main()
