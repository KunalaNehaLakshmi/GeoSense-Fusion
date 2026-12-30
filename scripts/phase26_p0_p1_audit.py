"""Phase 26 Phase 0 (Baseline Registry & P22-P25 Reproduction) + Phase 1 (Label Timing & 50-Event Review Audit)."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.labels import future_event_labels
from geosense.data.real_dataset import BLOCKAGE_SCENARIOS, discover_source
from geosense.decision.handoff import blockage_events
from geosense.evaluation.blockage_metrics import (
    classification_summary,
    expected_calibration_error,
    recall_by_lead_time,
)
from geosense.experiments.ledger import append_ledger_row

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
OUT26 = ROOT / "results/real_data/phase26"
REV_DIR = OUT26 / "event_review_seqs"
LEDGER = ROOT / "results/experiment_ledger.csv"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_phase26_phase0_reproduction() -> dict:
    """Verify P22 + P24 + P25 baselines from stored summaries, checkpoints, and prediction files."""
    p25_b = json.loads((ROOT / "results/real_data/phase25/stage_b_power/stage_b_summary.json").read_text())
    p25_c = json.loads((ROOT / "results/real_data/phase25/stage_c_camera/stage_c_summary.json").read_text())
    p25_d = json.loads((ROOT / "results/real_data/phase25/stage_d_lidar2d/stage_d_summary.json").read_text())
    p25_e = json.loads((ROOT / "results/real_data/phase25/stage_e_mm6/stage_e_summary.json").read_text())
    p25_f = json.loads((ROOT / "results/real_data/phase25/stage_f_all11/stage_f_summary.json").read_text())
    imm = json.loads((ROOT / "results/real_data/phase25/immutable_baseline_registry.json").read_text())
    p0_res = json.loads((ROOT / "results/real_data/phase0/baseline_rescore.json").read_text())

    def _recompute_npz(rel_npz: str) -> dict:
        z = np.load(ROOT / rel_npz, allow_pickle=True)
        out = {}
        for hi, hc in enumerate(("y_0.5", "y_1", "y_2")):
            m = ~np.isnan(z["y_true"][:, hi])
            yy = z["y_true"][m, hi].astype(int)
            pp = np.clip(z["probs"][m, hi].astype(float), 1e-7, 1.0 - 1e-7)
            out[hc] = {
                "pr_auc": round(float(average_precision_score(yy, pp)), 4),
                "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
                "ece": round(float(expected_calibration_error(yy, pp)), 4),
            }
        return out

    baselines = []
    # Check each baseline table row directly
    # 1. all11_pwr64_hybrid_tcn (Phase 24 3-seed)
    p24_pwr_runs = [e for e in imm["p22_and_p24_entries"] if e["track"] == "all11_pwr64_hybrid_tcn"]
    baselines.append({
        "name": "all11_pwr64_hybrid_tcn", "phase": "phase24", "split": "all_11_scenarios_sensor [21,24,27]",
        "calibration": "post_val_platt", "seeds": [0, 1, 2],
        "reported_y1_pr_auc": 0.3109,
        "recomputed_y1_mean": round(float(np.mean([r["y1_pr_auc"] for r in p24_pwr_runs])), 4),
        "per_seed_ckpts": [{"seed": r["seed"], "ckpt": r["ckpt_path"], "sha256_ok": _sha256(ROOT / r["ckpt_path"]) == r["sha256"], "y1_pr": r["y1_pr_auc"]} for r in p24_pwr_runs],
    })

    # 2. p25_feat_hybrid_tcn (Phase 25 3-seed)
    b_re = [_recompute_npz(f"results/real_data/phase25/stage_b_power/p25_feat_hybrid_tcn_s{s}_test_preds.npz") for s in (0, 1, 2)]
    baselines.append({
        "name": "p25_feat_hybrid_tcn", "phase": "phase25", "split": "all_11_scenarios_sensor [21,24,27]",
        "calibration": "post_val_platt", "seeds": [0, 1, 2],
        "reported_y1_pr_auc": 0.3508,
        "recomputed_y1_mean": round(float(np.mean([x["y_1"]["pr_auc"] for x in b_re])), 4),
        "recomputed_y05_mean": round(float(np.mean([x["y_0.5"]["pr_auc"] for x in b_re])), 4),
        "per_seed_npz": b_re,
    })

    # 3. cam_p25_ms_attn (Phase 25 3-seed)
    c_re = [_recompute_npz(f"results/real_data/phase25/stage_c_camera/cam_p25_ms_attn_s{s}_test_preds.npz") for s in (0, 1, 2)]
    baselines.append({
        "name": "cam_p25_ms_attn", "phase": "phase25", "split": "multimodal_6_scenarios_v2 [21,24]",
        "calibration": "post_val_platt", "seeds": [0, 1, 2],
        "reported_y1_pr_auc": 0.6977,
        "recomputed_y1_mean": round(float(np.mean([x["y_1"]["pr_auc"] for x in c_re])), 4),
        "recomputed_y05_mean": round(float(np.mean([x["y_0.5"]["pr_auc"] for x in c_re])), 4),
        "per_seed_npz": c_re,
    })

    # 4. mm6_p24_bal25_gpszero (Phase 24 3-seed)
    p24_mm_runs = [e for e in imm["p22_and_p24_entries"] if e["track"] == "mm6_p24_bal25_gpszero"]
    baselines.append({
        "name": "mm6_p24_bal25_gpszero", "phase": "phase24", "split": "multimodal_6_scenarios_v2 [21,24]",
        "calibration": "post_val_platt", "seeds": [0, 1, 2],
        "reported_y1_pr_auc": 0.7126,
        "recomputed_y1_mean": round(float(np.mean([r["y1_pr_auc"] for r in p24_mm_runs])), 4),
        "per_seed_ckpts": [{"seed": r["seed"], "ckpt": r["ckpt_path"], "sha256_ok": _sha256(ROOT / r["ckpt_path"]) == r["sha256"], "y1_pr": r["y1_pr_auc"]} for r in p24_mm_runs],
    })

    # 5. mm6_p25_gated_tcn (Phase 25 3-seed)
    baselines.append({
        "name": "mm6_p25_gated_tcn", "phase": "phase25", "split": "multimodal_6_scenarios_v2 [21,24]",
        "calibration": "post_val_platt", "seeds": [0, 1, 2],
        "reported_y1_pr_auc": 0.7035,
        "recomputed_y1_mean": p25_e["winner_3seed_agg"]["y1_pr_mean"],
        "per_seed_ckpts": [{"seed": r["seed"], "ckpt": r["ckpt"], "sha256_ok": _sha256(ROOT / r["ckpt"]) == r["sha256"], "y1_pr": r["test_metrics"]["y_1"]["pr_auc"]} for r in p25_e["winner_3seed_runs"]],
    })

    # 6. all11_spatial_p64_lidar_res (Phase 25 3-seed)
    baselines.append({
        "name": "all11_spatial_p64_lidar_res", "phase": "phase25", "split": "all_11_scenarios_sensor [21,24,27]",
        "calibration": "post_val_regime_platt", "seeds": [0, 1, 2],
        "reported_y1_pr_auc": 0.5804,
        "recomputed_y1_mean": p25_f["winner_3seed_agg"]["y1_pr_mean"],
        "per_seed_ckpts": [{"seed": r["seed"], "ckpt": r["ckpt"], "sha256_ok": _sha256(ROOT / r["ckpt"]) == r["sha256"], "y1_pr": r["test_metrics"]["y_1"]["pr_auc"]} for r in p25_f["winner_3seed_runs"]],
    })

    # 7. p25_corridor_bev_gru (Phase 25 3-seed)
    d_re = [_recompute_npz(f"results/real_data/phase25/stage_d_lidar2d/p25_corridor_bev_gru_s{s}_test_preds.npz") for s in (0, 1, 2)]
    baselines.append({
        "name": "p25_corridor_bev_gru", "phase": "phase25", "split": "lidar2d_cache [24,27]",
        "calibration": "post_val_platt", "seeds": [0, 1, 2],
        "reported_y1_pr_auc": 0.7527,
        "recomputed_y1_mean": round(float(np.mean([x["y_1"]["pr_auc"] for x in d_re])), 4),
        "per_seed_npz": d_re,
    })

    # Also summarize Phase 22 lead-time recall reproduction from phase0 baseline_rescore
    lt_3 = [p0_res["unified"][f"mm6_all_gated_tcn_d48_s{s}"]["lead_time_recall_max_risk"] for s in (0, 1, 2)]
    lt_summary = {
        "<0.5s_mean": round(float(np.mean([x["<0.5s"]["frame_recall"] for x in lt_3])), 4),
        "0.5-1s_mean": round(float(np.mean([x["0.5-1s"]["frame_recall"] for x in lt_3])), 4),
        "1-2s_mean": round(float(np.mean([x["1-2s"]["frame_recall"] for x in lt_3])), 4),
        "per_seed": lt_3,
    }
    return {"baselines_7": baselines, "mm6_p22_lead_time_recall": lt_summary}


def run_phase26_phase1_audit() -> dict:
    """50+ event multi-modal review CSV, horizon semantics verification, and +-1 frame sensitivity audit."""
    REV_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(26)

    # Pick ~4-5 events across each of the 11 timestamped scenarios + 4 from s16 (~52 events total)
    review_rows = []
    semantics_rows = []
    ev_global_id = 0

    for sid in BLOCKAGE_SCENARIOS:
        eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        has_ts = bool(eps[0]["has_timestamp"].iloc[0])

        # Verify target semantics across all episodes in this scenario
        n_total = sum(len(e) for e in eps)
        n_inv_lbl = sum(int(e["blocked"].isna().sum()) for e in eps)
        dts = np.concatenate([np.diff(e["t_sec"].to_numpy(float)) for e in eps if has_ts and len(e) > 1]) if has_ts else np.array([])
        fps = round(1.0 / max(float(np.median(dts[dts > 0])), 1e-6), 2) if len(dts) else None

        # Compare target definitions at h=1.0s on first timestamped episode
        sem_info = {}
        if has_ts:
            ep0 = eps[0]
            ts = pd.to_datetime(ep0["t_sec"].to_numpy(float), unit="s", utc=True)
            blk = ep0["blocked"].to_numpy(float)
            y_int = future_event_labels(ts, ep0["blocked"], 1.0).to_numpy(float)
            # Exact-at-t+h (nearest sample at t+1.0s)
            t_arr = ep0["t_sec"].to_numpy(float)
            exact_idx = np.clip(np.searchsorted(t_arr, t_arr + 1.0, side="left"), 0, len(t_arr) - 1)
            y_exact = np.where((t_arr + 1.0 <= t_arr[-1]) & (~np.isnan(y_int)), blk[exact_idx], np.nan)
            m = ~np.isnan(y_int)
            sem_info = {
                "interval_pos_pct": round(100.0 * float(y_int[m].mean()), 3),
                "exact_at_t_plus_1s_pos_pct": round(100.0 * float(y_exact[m].mean()), 3),
                "agreement_interval_vs_exact": round(float((y_int[m] == y_exact[m]).mean()), 4),
            }

        semantics_rows.append({
            "scenario_id": sid, "n_episodes": len(eps), "rows": n_total, "has_timestamp": has_ts,
            "fps": fps, "invalid_or_nan_labels": n_inv_lbl, **sem_info,
        })

        # Sample up to 4-5 non-censored events for detailed visual + sensor review
        cand = []
        for ep_i, ep in enumerate(eps):
            evs = blockage_events(ep["t_sec"].to_numpy(float), (ep["blocked"] == 1).to_numpy())
            for st, en in evs:
                if st >= 10 and st < len(ep) - 5:
                    cand.append((ep_i, ep.reset_index(drop=True), st, en))
        n_pick = min(5 if sid in (17, 20, 21, 24, 25, 28) else 3, len(cand))
        picks = sorted(rng.choice(len(cand), size=n_pick, replace=False).tolist()) if n_pick else []

        with discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") as src:
            for pk in picks:
                ep_i, ep, st, en = cand[pk]
                t_arr = ep["t_sec"].to_numpy(float)
                t0 = float(t_arr[st]) if has_ts else st * 0.11
                pwr = ep["pwr_max"].to_numpy(float)
                blk = ep["blocked"].to_numpy(float)
                codes = ep["label_code"].to_numpy(float)
                p_ref = max(float(np.nanmedian(pwr[max(0, st - 25) : st])) if st > 0 else float(np.nanmax(pwr)), 1e-9)
                i_lo = max(0, int(np.searchsorted(t_arr, t0 - 2.0)) if has_ts else st - 18)
                i_hi = min(len(ep) - 1, int(np.searchsorted(t_arr, t0 + 1.0)) if has_ts else st + 9)

                # Pick 6 frames across [-2, -1, -0.5, 0, +0.5, +1.0] for strip image
                strip_frames = []
                for off in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0):
                    fi = int(np.clip(np.argmin(np.abs(t_arr - (t0 + off))) if has_ts else st + int(round(off / 0.11)), 0, len(ep) - 1))
                    key, _ = src.resolve_member(ep["rgb_path"].iloc[fi])
                    im = cv2.imdecode(np.frombuffer(src.read_bytes(key), dtype=np.uint8), cv2.IMREAD_COLOR) if key else None
                    th = cv2.resize(im, (180, 108)) if im is not None else np.zeros((108, 180, 3), np.uint8)
                    col = (30, 30, 230) if blk[fi] == 1 else (30, 200, 30)
                    cv2.rectangle(th, (0, 0), (179, 107), col, 2 if off == 0.0 else 1)
                    det_str = f"d={int(ep['yolo_n_det'].iloc[fi])}" if ("yolo_n_det" in ep and ep["cam_ok"].iloc[fi] > 0.5) else "no_det"
                    lid_str = f" L={ep['lid_min_range'].iloc[fi]:.1f}m" if ("lid_ok" in ep and ep["lid_ok"].iloc[fi] > 0.5) else ""
                    cv2.rectangle(th, (0, 0), (180, 22), (0, 0, 0), -1)
                    cv2.putText(th, f"s{sid} {off:+.1f}s B={int(blk[fi])} {det_str}{lid_str}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1)
                    strip_frames.append(th)
                strip_p = REV_DIR / f"ev{ev_global_id:02d}_s{sid:02d}_ep{ep_i}_f{st}.jpg"
                cv2.imwrite(str(strip_p), np.hstack(strip_frames))

                # Earliest visual det & pwr 50% drop time relative to t0
                pre_vis = ep.iloc[i_lo : st + 1]
                vis_lead = None
                if "yolo_n_det" in ep and (ep["cam_ok"].iloc[i_lo:st+1] > 0.5).any():
                    hits = np.flatnonzero(pre_vis["yolo_n_det"].to_numpy() > 0)
                    if len(hits):
                        vis_lead = round(float((t_arr[i_lo + hits[0]] - t0) if has_ts else ((i_lo + hits[0] - st) * 0.11)), 3)

                p_min = float(np.nanmin(pwr[max(0, st - 4) : i_hi + 1]))
                p_drop_t = None
                if p_ref - p_min > 0.15 * p_ref:
                    dh = np.flatnonzero(pwr[i_lo : i_hi + 1] <= (p_ref - 0.5 * (p_ref - p_min)))
                    if len(dh):
                        pi = i_lo + int(dh[0])
                        p_drop_t = round(float((t_arr[pi] - t0) if has_ts else ((pi - st) * 0.11)), 3)

                review_rows.append({
                    "event_id": ev_global_id,
                    "scenario_id": sid,
                    "episode_idx": ep_i,
                    "onset_frame": st,
                    "end_frame": en,
                    "onset_t_sec": round(t0, 3),
                    "label_code": float(codes[st]) if np.isfinite(codes[st]) else None,
                    "has_vision_feats": bool("cam_ok" in ep and ep["cam_ok"].iloc[st] > 0.5),
                    "has_lidar2d": bool("lid_ok" in ep and ep["lid_ok"].iloc[st] > 0.5),
                    "earliest_det_offset_s": vis_lead,
                    "pwr_50pct_drop_offset_s": p_drop_t,
                    "pwr_drop_depth_ratio": round(float((p_ref - p_min) / p_ref), 4),
                    "lidar_min_range_at_onset_m": round(float(ep["lid_min_range"].iloc[st]), 3) if ("lid_ok" in ep and ep["lid_ok"].iloc[st] > 0.5) else None,
                    "review_strip": str(strip_p.relative_to(ROOT)).replace("\\", "/"),
                })
                ev_global_id += 1

    rev_csv = ROOT / "reports/PHASE26_EVENT_REVIEW.csv"
    with rev_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()))
        w.writeheader(); w.writerows(review_rows)

    # 1.3 +-1 frame evaluation tolerance sensitivity on mm6_all_gated_tcn_d48_s0 (read-only over saved preds!)
    z_mm = np.load(ROOT / "results/real_data/phase22/unified/mm6_all_gated_tcn_d48_s0_test_preds.npz")
    y1 = z_mm["y_true"][:, 1]
    p1 = z_mm["probs"][:, 1]
    meta = z_mm["meta"]
    m_base = ~np.isnan(y1)
    ap_exact = round(float(average_precision_score(y1[m_base].astype(int), p1[m_base])), 4)

    # Build +-1 frame tolerant prediction score (max(prob[t-1..t+1])) or shifted onset inside each episode
    p1_tol = p1.copy()
    for seq in np.unique(meta[:, 0]):
        idx = np.flatnonzero(meta[:, 0] == seq)
        arr = p1[idx]
        arr_tol = np.maximum.reduce([np.r_[arr[0], arr[:-1]], arr, np.r_[arr[1:], arr[-1]]])
        p1_tol[idx] = arr_tol
    ap_tol1 = round(float(average_precision_score(y1[m_base].astype(int), p1_tol[m_base])), 4)

    # Label -1 frame onset shift test (purely sensitivity analysis, labels never overwritten!)
    y1_shift_neg1 = y1.copy()
    for seq in np.unique(meta[:, 0]):
        idx = np.flatnonzero(meta[:, 0] == seq)
        arr_y = y1[idx]
        # Advance onset label by 1 frame (y=1 at t if y[t]==1 or y[t+1]==1)
        nxt = np.r_[arr_y[1:], np.nan]
        y1_shift_neg1[idx] = np.where((arr_y == 1) | (nxt == 1), 1.0, np.where(np.isnan(arr_y), np.nan, 0.0))
    m_sh = ~np.isnan(y1_shift_neg1)
    ap_shift_neg1 = round(float(average_precision_score(y1_shift_neg1[m_sh].astype(int), p1[m_sh])), 4)

    return {
        "n_events_reviewed": len(review_rows),
        "scenario_semantics": semantics_rows,
        "uncertainty_pm1_sensitivity_mm6_s0": {
            "exact_y1_pr_auc": ap_exact,
            "pm1_frame_pred_tolerance_pr_auc": ap_tol1,
            "label_minus1_frame_shift_sensitivity_pr_auc": ap_shift_neg1,
            "note": "Official labels remain untouched; +-1 frame check is diagnostic only.",
        },
        "label_audit_phase0_2_summary": json.loads((ROOT / "results/real_data/phase0/label_audit.json").read_text()),
    }


def main() -> None:
    OUT26.mkdir(parents=True, exist_ok=True)
    p0 = run_phase26_phase0_reproduction()
    p1 = run_phase26_phase1_audit()
    res = {"phase0_reproduction": p0, "phase1_audit": p1}
    atomic_write_json(res, OUT26 / "p0_p1_audit.json")
    print("=== P26 PHASE 0 REPRODUCTION ===")
    for b in p0["baselines_7"]:
        print(f"  {b['name']:30s} | reported={b['reported_y1_pr_auc']:.4f} | recomputed={b['recomputed_y1_mean']:.4f}")
    print("  MM6 Lead-Time Recall:", p0["mm6_p22_lead_time_recall"])
    print("=== P26 PHASE 1 AUDIT ===")
    print("  Events reviewed:", p1["n_events_reviewed"], "| +-1 frame sensitivity:", p1["uncertainty_pm1_sensitivity_mm6_s0"])


if __name__ == "__main__":
    main()
