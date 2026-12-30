"""Phase 0.4: Learning Curve (25% / 50% / 100% of Training Events across 3 Seeds)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_features import POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import blockage_events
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

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
MOD_CAMPWR = {"vision": VISION_V2, "power": POWER_V2}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid"}
T_WIN = 10


def _subset_episodes_by_events(episodes: list[pd.DataFrame], frac: float) -> tuple[list[pd.DataFrame], int]:
    """Slice each episode chronologically to cover `frac` of its blockage events."""
    if frac >= 0.999:
        n_ev = sum(sum(1 for st, _ in blockage_events(e["t_sec"].to_numpy(), (e["blocked"] == 1).to_numpy()) if st > 0) for e in episodes)
        return episodes, n_ev
    out = []
    n_ev_kept = 0
    for ep in episodes:
        t = ep["t_sec"].to_numpy()
        blk = (ep["blocked"] == 1).to_numpy()
        evs = [(st, en) for st, en in blockage_events(t, blk) if st > 0]
        if not evs:
            cut = max(T_WIN + 5, int(round(len(ep) * frac)))
            out.append(ep.iloc[:cut].copy())
        else:
            k = max(1, int(round(len(evs) * frac)))
            n_ev_kept += k
            _, last_en = evs[k - 1]
            cut = min(len(ep), last_en + 10)
            out.append(ep.iloc[:cut].copy())
    return out, n_ev_kept


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True

    tr_eps = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")
    va_eps = pd.read_pickle(SPLIT_V2 / "val_episodes.pkl")
    te_eps = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")

    va_d = build_arrays(va_eps, MOD_CAMPWR, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    te_d = build_arrays(te_eps, MOD_CAMPWR, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    va_ep_ids = va_d["meta"][:, 0]
    te_ep_ids = te_d["meta"][:, 0]

    dims = {m: len(c) for m, c in MOD_CAMPWR.items()}
    val_probs_by_key = {}
    te_probs_by_key = {}
    summary = {"fractions": {}, "paired_comparisons_val": {}, "paired_comparisons_test": {}}

    for frac in (0.25, 0.50, 1.00):
        sub_tr, n_ev = _subset_episodes_by_events(tr_eps, frac)
        tr_d = build_arrays(sub_tr, MOD_CAMPWR, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        n_pos1 = int(np.nansum(tr_d["y"][:, 1] == 1))
        runs = []
        for sd in (0, 1, 2):
            t0 = time.perf_counter()
            torch.manual_seed(sd)
            np.random.default_rng(sd)
            mdl = FusionTemporalModel(dims, fusion="gated", head="tcn", d=48, n_horizons=3)
            cfg = TrainConfig(
                epochs=14, batch_size=256, lr=1.5e-3, weight_decay=1e-4, patience=4,
                modality_dropout=0.25, seed=sd, use_amp=(device == "cuda"), use_scheduler=True,
            )
            fit(mdl, tr_d, va_d, cfg, ckpt_path=None, device=device)
            pv = predict_proba(mdl, va_d, device=device, batch_size=512)
            pt = predict_proba(mdl, te_d, device=device, batch_size=512)
            thr1 = tune_threshold_val(va_d["y"][:, 1], pv[:, 1])
            vm = classification_summary(va_d["y"][:, 1], pv[:, 1], threshold=thr1)
            tm = classification_summary(te_d["y"][:, 1], pt[:, 1], threshold=thr1)
            val_probs_by_key[(frac, sd)] = pv[:, 1]
            te_probs_by_key[(frac, sd)] = pt[:, 1]
            el = round(time.perf_counter() - t0, 2)
            runs.append({
                "seed": sd, "val_y1": vm, "test_y1": tm, "elapsed_s": el,
                "val_ci95": block_bootstrap_ci(va_d["y"][:, 1], pv[:, 1], episode_ids=va_ep_ids, n_blocks=20, n_boot=300, seed=42),
                "test_ci95": block_bootstrap_ci(te_d["y"][:, 1], pt[:, 1], episode_ids=te_ep_ids, n_blocks=20, n_boot=300, seed=42),
            })
            append_ledger_row(
                LEDGER, f"phase0_4_lc_frac{int(frac*100)}_s{sd}",
                {"task": "learning_curve", "frac": frac, "modalities": ["vision", "power"], "d": 48},
                sd, "mm6_v2",
                {"val_y1_pr": vm["pr_auc"], "test_y1_pr": tm["pr_auc"], "n_train_events": n_ev, "n_train_win": len(tr_d["y"])},
                notes=f"Phase 0.4 learning curve frac={frac}", repo_root=ROOT,
            )
            print(f"[LC frac={frac:.2f} s{sd}] ev={n_ev} win={len(tr_d['y'])} | Val y1={vm['pr_auc']:.4f} | Test y1={tm['pr_auc']:.4f} [{el}s]", flush=True)

        v_prs = [r["val_y1"]["pr_auc"] for r in runs]
        t_prs = [r["test_y1"]["pr_auc"] for r in runs]
        summary["fractions"][f"{int(frac*100)}pct"] = {
            "frac": frac, "train_events": n_ev, "train_windows": int(len(tr_d["y"])), "train_pos_y1": n_pos1,
            "val_y1_pr_mean": round(float(np.mean(v_prs)), 4), "val_y1_pr_std": round(float(np.std(v_prs)), 4),
            "test_y1_pr_mean": round(float(np.mean(t_prs)), 4), "test_y1_pr_std": round(float(np.std(t_prs)), 4),
            "runs": runs,
        }

    # Paired bootstrap comparisons across seed-averaged predictions and seed 0
    for tag, f_hi, f_lo in (("50vs25", 0.50, 0.25), ("100vs50", 1.00, 0.50), ("100vs25", 1.00, 0.25)):
        va_hi = np.mean([val_probs_by_key[(f_hi, s)] for s in (0, 1, 2)], axis=0)
        va_lo = np.mean([val_probs_by_key[(f_lo, s)] for s in (0, 1, 2)], axis=0)
        te_hi = np.mean([te_probs_by_key[(f_hi, s)] for s in (0, 1, 2)], axis=0)
        te_lo = np.mean([te_probs_by_key[(f_lo, s)] for s in (0, 1, 2)], axis=0)
        summary["paired_comparisons_val"][tag] = paired_block_bootstrap_diff(va_d["y"][:, 1], va_hi, va_lo, episode_ids=va_ep_ids, n_blocks=20, n_boot=400, seed=42)
        summary["paired_comparisons_test"][tag] = paired_block_bootstrap_diff(te_d["y"][:, 1], te_hi, te_lo, episode_ids=te_ep_ids, n_blocks=20, n_boot=400, seed=42)

    atomic_write_json(summary, OUT_DIR / "learning_curve.json")
    print("Saved learning_curve.json")


if __name__ == "__main__":
    main()
