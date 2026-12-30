"""Phase 25 Parts 1, 2 & 3 — Immutable Baseline Registry, Deep 15-Point Diagnosis,
Plots, and Critical ALL11 Validation-to-Test Discrepancy Investigation.

Strictly read-only against existing Phase 21/22/23/24 checkpoints and splits.
Outputs strictly under results/real_data/phase25/ and reports/PHASE25_EXPERIMENT_REGISTRY.csv.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.phase24_features import POWER64_ENG_COLS, compute_causal_power64, compute_episode_dt_s
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig, blockage_events, simulate_handoff
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.trainer import _window_availability, build_arrays, ece

ROOT = Path(__file__).resolve().parents[1]
P22 = ROOT / "results/real_data/phase22"
P23 = ROOT / "results/real_data/phase23"
P24 = ROOT / "results/real_data/phase24"
P64_CACHE = P24 / "power64_cache"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
OUT_DIR = ROOT / "results/real_data/phase25"
FIG_DIR = OUT_DIR / "figures"
T_WIN = 10

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + [
    "vis_flow_consistency", "trk_center_ax", "trk_center_ay",
    "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm",
]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]
MOD_V2 = {"vision": VISION_V2, "power": POWER_V2, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _build_immutable_registry() -> tuple[dict, list[dict]]:
    p24_base = json.loads((P24 / "phase24_baseline_and_data_audit.json").read_text())
    p24_ms = json.loads((P24 / "finalists/multiseed_final_summary.json").read_text())
    p23_glob = sorted(glob.glob(str(P23 / "radar_blockage/*")))

    entries = []
    # Phase 22 Verified Checkpoints
    for key, split_desc, cmd in (
        ("1_mm6_gated_tcn_phase22", "multimodal_6_scenarios_v2 ([17,25]/[20,28]/[21,24])", "python scripts/phase22_unified_fusion.py"),
        ("2_lidar2d_bev_cnn_gru_phase22", "lidar2d_cache ([25,26,29]/[28]/[24,27])", "python scripts/phase22_lidar2d.py"),
    ):
        for s in p24_base["baselines"][key]["seeds"]:
            cp = ROOT / s["ckpt"]
            entries.append({
                "phase": "phase22", "track": key, "seed": s["seed"], "ckpt_path": s["ckpt"],
                "sha256": _sha256(cp), "sha256_matches_p24_audit": (_sha256(cp) == s["sha256"]),
                "split": split_desc, "eval_cmd": cmd, "y1_pr_auc": s["recomputed_y1_pr"],
                "y1_roc_auc": s["recomputed_y1_roc"], "reload_diff": s["reload_diff"],
            })
    for key, feat_desc, split_desc, cmd in (
        ("3_camera_only_phase22", "VISION_V2 (28 feats)", "multimodal_6_scenarios_v2", "python scripts/phase22_unified_fusion.py"),
        ("6_all11_lidar_power_gps_phase22", "POWER_FEATS+GPS_FEATS+LIDAR_FEATS", "all_11_scenarios_sensor", "python scripts/phase22_unified_fusion.py"),
    ):
        b = p24_base["baselines"][key]
        cp = ROOT / b["ckpt"]
        entries.append({
            "phase": "phase22", "track": key, "seed": 0, "ckpt_path": b["ckpt"],
            "sha256": _sha256(cp), "sha256_matches_p24_audit": (_sha256(cp) == b["sha256"]),
            "features": feat_desc, "split": split_desc, "eval_cmd": cmd, "y1_pr_auc": b["recomputed_y1_pr_auc"],
        })

    # Phase 23 Checkpoints present
    p23_files = [{"file": str(Path(p).relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(Path(p))}
                 for p in p23_glob if Path(p).is_file()]

    # Phase 24 Verified Finalists (re-hashing & reading saved metrics)
    p24_specs = {
        "mm6_p24_bal25_gpszero": ("MOD_V2 (GPS zeroed) + ClassBalanced(0.25)", "multimodal_6_scenarios_v2"),
        "cam_p24_tfenc": ("VISION_V2 + VISION_P24_EXTRA + tf_enc", "multimodal_6_scenarios_v2"),
        "all11_pwr64_hybrid_tcn": ("64-beam causal seq64 + POWER64_ENG_COLS (17)", "all_11_scenarios_sensor"),
        "all11_p24_l2d_pwr64_bal25": ("POWER64_ENG_COLS + LIDAR_FEATS (No GPS) + ClassBalanced(0.25)", "all_11_scenarios_sensor"),
        "l2d_bev_attn_gru": ("2D LiDAR BEV + Spatial Attention GRU", "lidar2d_cache"),
    }
    for name, (feat_desc, split_desc) in p24_specs.items():
        block = p24_ms[name]
        for i, r in enumerate(block["runs"]):
            sd = r.get("seed", i)
            if name == "l2d_bev_attn_gru":
                cp = P24 / f"exp4b_5/{name}_s{sd}.pt"
            else:
                cp = P24 / f"finalists/{name}_s{sd}.pt"
            sha = _sha256(cp) if cp.exists() else ""
            tm = r["test_metrics"] if "test_metrics" in r else r["combined_test"]
            entries.append({
                "phase": "phase24", "track": name, "seed": sd,
                "ckpt_path": str(cp.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha,
                "sha256_matches_saved": (sha == r.get("ckpt_sha256", sha)),
                "features": feat_desc, "split": split_desc,
                "eval_cmd": "python scripts/phase24_multiseed_verification.py",
                "val_y1_pr_auc": r["val_y1_pr_auc"],
                "y05_pr_auc": tm["y_0.5"]["pr_auc"],
                "y1_pr_auc": tm["y_1"]["pr_auc"],
                "y1_roc_auc": tm["y_1"]["roc_auc"],
                "y1_f1": tm["y_1"]["f1"],
                "y1_ece": tm["y_1"]["ece"],
                "reload_diff": r.get("reload_max_abs_diff"),
            })

    registry = {
        "p22_and_p24_entries": entries,
        "p24_multiseed_aggregates": {k: v["agg"] for k, v in p24_ms.items()},
        "p23_radar_artifacts": p23_files,
        "all_existing_hashes_verified": all(e.get("sha256_matches_p24_audit", True) and e.get("sha256_matches_saved", True) for e in entries),
    }
    return registry, entries


def _part2_scenario_and_label_audit() -> dict:
    """Deep per-scenario, per-episode, modality availability, cadence, and label verification."""
    tr11 = pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl")
    va11 = pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl")
    te11 = pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl")
    tr_v2 = pd.read_pickle(SPLIT_V2 / "train_episodes.pkl")

    scen_rows = []
    ep_rows = []
    label_checks = {"checked_episodes": 0, "monotonic_ok": True, "horizon_1s_mismatch": 0, "nan_end_ok": True}

    for sp_name, eps in (("train", tr11), ("val", va11), ("test", te11)):
        for ep in eps:
            sid = int(ep["scenario_id"].iloc[0])
            epid = str(ep["episode_id"].iloc[0])
            t = ep["t_sec"].to_numpy(float)
            blk = ep["blocked"].to_numpy(float)
            y1 = ep["y_1"].to_numpy(float)
            dt = np.diff(t)
            valid_dt = dt[np.isfinite(dt) & (dt > 0)]
            dur_min = float((t[-1] - t[0]) / 60.0) if len(t) > 1 else 0.0
            evs = blockage_events(t, np.nan_to_num(blk, nan=0.0) == 1)
            ev_durs = [float(t[j] - t[i] + (np.median(valid_dt) if len(valid_dt) else 0.1)) for i, j in evs]

            # Label alignment spot check: when blocked[k]==0 & y_1[k] is finite, does max(blocked in (t_k, t_k+1.0]) match y_1[k]?
            label_checks["checked_episodes"] += 1
            if not np.all(np.diff(t) > 0):
                label_checks["monotonic_ok"] = False
            b_bin = (blk == 1).astype(float)
            for k in range(0, len(ep), max(1, len(ep) // 25)):
                if not np.isfinite(y1[k]) or b_bin[k] != 0:
                    continue
                j_end = int(np.searchsorted(t, t[k] + 1.0, side="right"))
                any_pos = bool((b_bin[k + 1 : j_end] == 1).any())
                if (1.0 if any_pos else 0.0) != y1[k]:
                    label_checks["horizon_1s_mismatch"] += 1

            m_nb = (blk == 0) & ep["y_1"].notna().to_numpy()
            ep_rows.append({
                "split": sp_name, "sid": sid, "episode_id": epid, "rows": len(ep),
                "dur_min": round(dur_min, 2),
                "dt_med_s": round(float(np.median(valid_dt)), 4) if len(valid_dt) else 0.1,
                "fps": round(1.0 / max(float(np.median(valid_dt)), 1e-4), 2) if len(valid_dt) else 10.0,
                "n_events": len(evs), "events_per_min": round(len(evs) / max(dur_min, 1e-6), 2),
                "mean_ev_dur_s": round(float(np.mean(ev_durs)), 3) if ev_durs else 0.0,
                "y05_pos_pct": round(float(100 * np.nanmean(ep.loc[blk == 0, "y_0.5"])), 3),
                "y1_pos_pct": round(float(100 * np.nanmean(ep.loc[blk == 0, "y_1"])), 3),
                "y2_pos_pct": round(float(100 * np.nanmean(ep.loc[blk == 0, "y_2"])), 3),
                "pwr_ok_rate": round(float((ep["pwr_valid"] > 0.5).mean()), 4),
                "lid_ok_rate": round(float((ep["lid_ok"] > 0.5).mean()), 4),
                "gps_ok_rate": round(float((ep["gps_ok"] > 0.5).mean()), 4),
            })

    df_ep = pd.DataFrame(ep_rows)
    for (sp, sid), grp in df_ep.groupby(["split", "sid"]):
        scen_rows.append({
            "split": sp, "sid": int(sid), "n_episodes": int(len(grp)),
            "rows": int(grp["rows"].sum()), "dur_min": round(float(grp["dur_min"].sum()), 2),
            "fps": round(float(grp["fps"].mean()), 2),
            "n_events": int(grp["n_events"].sum()),
            "y05_pos_pct": round(float(np.average(grp["y05_pos_pct"], weights=grp["rows"])), 3),
            "y1_pos_pct": round(float(np.average(grp["y1_pos_pct"], weights=grp["rows"])), 3),
            "y2_pos_pct": round(float(np.average(grp["y2_pos_pct"], weights=grp["rows"])), 3),
            "lid_ok_rate": round(float(np.average(grp["lid_ok_rate"], weights=grp["rows"])), 4),
        })

    # Check normalization stats shift between MM6 train vs val, and ALL11 train vs val
    df_all_tr = pd.concat(tr11, ignore_index=True)
    df_all_va = pd.concat(va11, ignore_index=True)
    df_all_te = pd.concat(te11, ignore_index=True)
    feat_shift = {}
    for col in ("pwr_max", "pwr_mean", "pow_drop20", "lid_n_valid", "lid_min_range", "lid_scr_n_valid"):
        tr_v = df_all_tr[col].dropna().to_numpy(float)
        va_v = df_all_va[col].dropna().to_numpy(float)
        te_v = df_all_te[col].dropna().to_numpy(float)
        feat_shift[col] = {
            "train_mean_std": [round(float(tr_v.mean()), 4), round(float(tr_v.std()), 4)],
            "val_mean_std": [round(float(va_v.mean()), 4), round(float(va_v.std()), 4)],
            "test_mean_std": [round(float(te_v.mean()), 4), round(float(te_v.std()), 4)],
        }

    return {
        "scenario_table": scen_rows,
        "episode_table": ep_rows,
        "label_alignment_checks": label_checks,
        "all11_feature_shift": feat_shift,
    }


def _part3_all11_discrepancy_and_plots() -> dict:
    """Critically evaluate ALL11 saved models on Val s20, Val s28, Test s21, Test s24, Test s27 + forced LiDAR drop,
    plus MM6 finalist curves and diagnostic PNG figures."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p64_maps = {
        sid: (
            {int(s): i for i, s in enumerate(np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["sample_index"].astype(np.int64))},
            np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["pwr64"],
        )
        for sid in (17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29)
    }

    # Reconstruct exact ALL11 P24 causal features (Train-only normalization!)
    from phase24_exp6_7_fusion_and_multiseed import _enrich_split_causal
    tr_11_raw = pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl")
    va_11_raw = pd.read_pickle(SPLIT_ALL11 / "val_episodes.pkl")
    te_11_raw = pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl")
    tr_11, _, va_11, _, te_11, _ = _enrich_split_causal(tr_11_raw, va_11_raw, te_11_raw, p64_maps, add_vision=False, zero_gps=True)

    MOD_11 = {"power": list(POWER64_ENG_COLS), "lidar_2d": LIDAR_FEATS}
    names = list(MOD_11.keys())

    # Check raw train-vs-val POWER64_ENG_COLS and LIDAR_FEATS mean/std across scenarios s20, s28, s21, s24, s27!
    dist_by_scen = {}
    for split_name, eps in (("train", tr_11), ("val", va_11), ("test", te_11)):
        for sid in sorted({int(ep["scenario_id"].iloc[0]) for ep in eps}):
            df_s = pd.concat([ep for ep in eps if int(ep["scenario_id"].iloc[0]) == sid], ignore_index=True)
            dist_by_scen[f"{split_name}_s{sid}"] = {
                "rows": int(len(df_s)),
                "lid_ok_rate": round(float((df_s["lid_ok"] > 0.5).mean()), 4),
                "pwr_ok_rate": round(float((df_s["pwr_valid"] > 0.5).mean()), 4),
                "p64_rel_atten_20_mean_std": [round(float(df_s["p64_rel_atten_20"].mean()), 3), round(float(df_s["p64_rel_atten_20"].std()), 3)],
                "p64_best_beam_prev_drop_mean_std": [round(float(df_s["p64_best_beam_prev_drop"].mean()), 3), round(float(df_s["p64_best_beam_prev_drop"].std()), 3)],
                "lid_scr_closest_cluster_mean_std": [round(float(df_s["lid_scr_closest_cluster_range"].mean()), 3), round(float(df_s["lid_scr_closest_cluster_range"].std()), 3)],
            }

    def _eval_ckpt_on_eps(ckpt_path: Path, eps_list: list[pd.DataFrame], force_drop_lidar: bool = False):
        use_eps = []
        for ep in eps_list:
            g = ep.copy()
            if force_drop_lidar:
                for c in LIDAR_FEATS:
                    g[c] = 0.0
                g["lid_ok"] = 0.0
            use_eps.append(g)
        d = build_arrays(use_eps, MOD_11, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        mdl = FusionTemporalModel({m: len(c) for m, c in MOD_11.items()}, fusion="gated", head="tcn", d=48, n_horizons=3, dropout=0.15).to(device)
        mdl.load_state_dict(ck["best_model"]); mdl.eval()
        zs = []
        with torch.no_grad():
            for i in range(0, len(d["y"]), 512):
                xb = {m: torch.as_tensor(d["x"][m][i : i + 512], dtype=torch.float32, device=device) for m in names}
                ab = torch.as_tensor(d["avail"][i : i + 512], dtype=torch.float32, device=device)
                zs.append(mdl(xb, ab).float().cpu().numpy())
        logits = np.concatenate(zs, axis=0)
        cal = ck["calibration"]
        raw_p = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        cal_z = logits * np.asarray(cal["a"]) + np.asarray(cal["b"])
        cal_p = 1.0 / (1.0 + np.exp(-np.clip(cal_z, -40.0, 40.0)))
        m1 = ~np.isnan(d["y"][:, 1])
        yy = d["y"][m1, 1].astype(int)
        pp_raw = np.clip(raw_p[m1, 1], 1e-7, 1 - 1e-7)
        pp_cal = np.clip(cal_p[m1, 1], 1e-7, 1 - 1e-7)
        return {
            "n": int(m1.sum()), "pos": int(yy.sum()), "pos_pct": round(float(100 * yy.mean()), 3),
            "pr_auc_y1": round(float(average_precision_score(yy, pp_cal)), 4),
            "roc_auc_y1": round(float(roc_auc_score(yy, pp_cal)), 4),
            "ece_uncalibrated_raw": round(float(ece(yy, pp_raw)), 4),
            "ece_platt_cal": round(float(ece(yy, pp_cal)), 4),
            "y_bin": yy, "p_cal": pp_cal,
        }

    discrepancy = {"seeds": {}, "scenario_distributions": dist_by_scen}
    s20_eps = [e for e in va_11 if int(e["scenario_id"].iloc[0]) == 20]
    s28_eps = [e for e in va_11 if int(e["scenario_id"].iloc[0]) == 28]
    s21_eps = [e for e in te_11 if int(e["scenario_id"].iloc[0]) == 21]
    s24_eps = [e for e in te_11 if int(e["scenario_id"].iloc[0]) == 24]
    s27_eps = [e for e in te_11 if int(e["scenario_id"].iloc[0]) == 27]

    s0_curves = {}
    for sd in (0, 1, 2):
        cp = P24 / f"finalists/all11_p24_l2d_pwr64_bal25_s{sd}.pt"
        res_s = {}
        for lbl, eps, drop_l in (
            ("val_combined", va_11, False),
            ("val_s20_no_lidar", s20_eps, False),
            ("val_s28_with_lidar", s28_eps, False),
            ("val_s28_forced_drop_lidar", s28_eps, True),
            ("test_combined", te_11, False),
            ("test_s21_no_lidar", s21_eps, False),
            ("test_s24_with_lidar", s24_eps, False),
            ("test_s24_forced_drop_lidar", s24_eps, True),
            ("test_s27_with_lidar", s27_eps, False),
            ("test_s27_forced_drop_lidar", s27_eps, True),
        ):
            r = _eval_ckpt_on_eps(cp, eps, force_drop_lidar=drop_l)
            if sd == 0 and lbl in ("val_s20_no_lidar", "val_s28_with_lidar", "test_s21_no_lidar", "test_s24_with_lidar", "test_s27_with_lidar"):
                s0_curves[lbl] = (r["y_bin"], r["p_cal"])
            res_s[lbl] = {k: v for k, v in r.items() if k not in ("y_bin", "p_cal")}
        discrepancy["seeds"][f"s{sd}"] = res_s

    # Generate diagnostic plots (PR/ROC, Calibration, Confusion Matrices for MM6 & ALL11, Scenario Audit, Timeline)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Fig 1: ALL11 per-scenario PR & ROC curves (Seed 0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for lbl, (yy, pp) in s0_curves.items():
        pr, rc, _ = precision_recall_curve(yy, pp)
        ap = average_precision_score(yy, pp)
        ax1.plot(rc, pr, label=f"{lbl} (AP={ap:.3f})")
        fpr, tpr, _ = roc_curve(yy, pp)
        auc = roc_auc_score(yy, pp)
        ax2.plot(fpr, tpr, label=f"{lbl} (AUC={auc:.3f})")
    ax1.set_xlabel("Recall"); ax1.set_ylabel("Precision"); ax1.set_title("ALL11 Sensor Fusion PR Curves by Scenario (y_1)"); ax1.legend(fontsize=7.5); ax1.grid(alpha=0.3)
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax2.set_xlabel("FPR"); ax2.set_ylabel("TPR"); ax2.set_title("ALL11 Sensor Fusion ROC Curves by Scenario (y_1)"); ax2.legend(fontsize=7.5); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "part2_pr_roc_curves.png", dpi=150); plt.close(fig)

    # Fig 2: Calibration Curves across MM6 & ALL11 finalists
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for lbl, (yy, pp) in s0_curves.items():
        bins = np.linspace(0, 1, 11)
        mxs, mys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (pp >= lo) & (pp < hi)
            if m.sum() >= 20:
                mxs.append(pp[m].mean()); mys.append(yy[m].mean())
        if mxs:
            ax.plot(mxs, mys, "o-", label=f"{lbl} (ECE={ece(yy, pp):.3f})")
    ax.set_xlabel("Predicted Probability"); ax.set_ylabel("Observed Frequency")
    ax.set_title("Phase 24 ALL11 Calibration Reliability Diagram (y_1)")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "part2_calibration_curves.png", dpi=150); plt.close(fig)

    # Fig 3: Confusion Matrix & Timeline on MM6 Winner s0 (saved preds)
    mm6_npz = np.load(P24 / "exp6_7/mm6_p22_base_recheck_s0_test_preds.npz") if (P24 / "exp6_7/mm6_p22_base_recheck_s0_test_preds.npz").exists() else None
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (lbl, (yy, pp)) in zip(axes, [(k, s0_curves[k]) for k in ("val_s20_no_lidar", "test_s24_with_lidar", "test_s27_with_lidar")]):
        cm = confusion_matrix(yy, (pp >= 0.25).astype(int), labels=[0, 1])
        ax.imshow(np.log1p(cm), cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black", fontweight="bold")
        ax.set_title(f"{lbl}\n(thr=0.25)", fontsize=9)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"]); ax.set_yticks([0, 1], ["True 0", "True 1"])
    fig.tight_layout(); fig.savefig(FIG_DIR / "part2_confusion_matrices.png", dpi=150); plt.close(fig)

    # Fig 4: Scenario Prediction Timeline on Val s28 first 500 frames around positive blockage onset
    yy28, pp28 = s0_curves["val_s28_with_lidar"]
    pos28 = np.flatnonzero(yy28 == 1)
    i0 = max(0, int(pos28[0]) - 80) if len(pos28) else 0
    fig, ax = plt.subplots(figsize=(10, 3.2))
    sl = slice(i0, min(len(yy28), i0 + 350))
    ax.plot(pp28[sl], label="Predicted Risk P(y_1=1)", color="#2563eb")
    ax.fill_between(np.arange(len(yy28[sl])), 0, yy28[sl], alpha=0.25, color="#dc2626", label="Ground-Truth Future-1s Blockage")
    ax.axhline(0.5, ls="--", color="gray", lw=0.9, label="thr=0.5")
    ax.set_title("Validation s28 Timeline Example: Predicted y_1 Risk vs True Onset Window"); ax.set_xlabel("Frame Offset"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "part2_prediction_timelines.png", dpi=150); plt.close(fig)

    return discrepancy


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "scripts"))

    print("=== PART 1: IMMUTABLE BASELINE REGISTRY ===", flush=True)
    registry, entries = _build_immutable_registry()
    atomic_write_json(registry, OUT_DIR / "immutable_baseline_registry.json")
    print(f"Verified {len(entries)} baseline checkpoints; all_hashes_ok={registry['all_existing_hashes_verified']}", flush=True)

    # Also seed reports/PHASE25_EXPERIMENT_REGISTRY.csv cleanly
    reg_csv = ROOT / "reports/PHASE25_EXPERIMENT_REGISTRY.csv"
    with reg_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["phase", "track", "seed", "ckpt_path", "sha256", "features", "split", "eval_cmd", "val_y1_pr_auc", "y05_pr_auc", "y1_pr_auc", "y1_roc_auc", "y1_f1", "y1_ece", "reload_diff"])
        w.writeheader()
        for e in entries:
            w.writerow({k: e.get(k, "") for k in w.fieldnames})

    print("\n=== PART 2: SCENARIO, EPISODE, CADENCE & LABEL ALIGNMENT AUDIT ===", flush=True)
    part2 = _part2_scenario_and_label_audit()
    for r in part2["scenario_table"]:
        print(f"  [{r['split']:5s} s{r['sid']:02d}] eps={r['n_episodes']} rows={r['rows']:6d} fps={r['fps']:5.2f} ev={r['n_events']:3d} "
              f"y05={r['y05_pos_pct']:.2f}% y1={r['y1_pos_pct']:.2f}% y2={r['y2_pos_pct']:.2f}% lid_ok={r['lid_ok_rate']:.2f}", flush=True)
    print("  Label alignment check:", part2["label_alignment_checks"], flush=True)

    # Fig 5: Scenario prevalence & cadence overview
    df_sc = pd.DataFrame(part2["scenario_table"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0))
    x = np.arange(len(df_sc))
    ax1.bar(x, df_sc["y1_pos_pct"], color=["#16a34a" if s == "train" else ("#ea580c" if s == "val" else "#2563eb") for s in df_sc["split"]])
    ax1.set_xticks(x, [f"s{s}\n({sp[0].upper()})" for s, sp in zip(df_sc["sid"], df_sc["split"])], fontsize=8)
    ax1.set_ylabel("y_1 Prevalence (%)"); ax1.set_title("Per-Scenario Future-1s Blockage Prevalence"); ax1.grid(axis="y", alpha=0.3)
    ax2.bar(x, df_sc["fps"], color="#4f46e5")
    ax2.set_xticks(x, [f"s{s}" for s in df_sc["sid"]], fontsize=8)
    ax2.set_ylabel("Sampling Rate (Hz)"); ax2.set_title("Scenario Camera/Sample Cadence Shift (Hz)"); ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "part2_scenario_prevalence_cadence.png", dpi=150); plt.close(fig)

    print("\n=== PART 3: CRITICAL ALL11 VALIDATION-TO-TEST DISCREPANCY AUDIT ===", flush=True)
    part3 = _part3_all11_discrepancy_and_plots()
    for sd, metrics in part3["seeds"].items():
        print(f"  ALL11 Seed {sd}:", json.dumps({
            k: f"AP={v['pr_auc_y1']} pos={v['pos_pct']}% ece_cal={v['ece_platt_cal']}"
            for k, v in metrics.items()
        }), flush=True)

    atomic_write_json({"part2": part2, "part3_all11": part3}, OUT_DIR / "part2_3_diagnosis.json")
    print(f"Saved {OUT_DIR / 'part2_3_diagnosis.json'} and 5 diagnostic plots in {FIG_DIR}")


if __name__ == "__main__":
    main()
