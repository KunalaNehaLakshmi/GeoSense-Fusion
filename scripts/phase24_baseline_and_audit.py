"""Phase 24A & 24B: Reproduce All 6 Baselines + Full Training Data Limitations & Imbalance Audit."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import blockage_events

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/real_data/phase24"
OUT.mkdir(parents=True, exist_ok=True)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit_baselines() -> dict:
    # 1. Phase 22 MM6 Gated-TCN (3 seeds -> 0.7053), Camera-only (0.6792), All11 (0.5587)
    uni_sum = json.loads((ROOT / "results/real_data/phase22/unified/phase22_unified_summary.json").read_text())
    l2d_sum = json.loads((ROOT / "results/real_data/phase22/lidar2d/phase22_lidar2d_summary.json").read_text())

    mm6_repro = []
    for run in uni_sum["champion_3seed_runs"]:
        z = np.load(ROOT / run["predictions_file"])
        m1 = ~np.isnan(z["y_true"][:, 1])
        ap1 = round(float(average_precision_score(z["y_true"][m1, 1].astype(int), z["probs"][m1, 1])), 4)
        roc1 = round(float(roc_auc_score(z["y_true"][m1, 1].astype(int), z["probs"][m1, 1])), 4)
        mm6_repro.append({
            "seed": run["seed"], "ckpt": run["checkpoint"], "sha256": _sha(ROOT / run["checkpoint"]),
            "recomputed_y1_pr": ap1, "recomputed_y1_roc": roc1, "reload_diff": run["reload_max_abs_diff"],
        })

    bev_repro = []
    for run in l2d_sum["multi_seed_top2"]["lidar2d_bev_cnn_gru"]["seeds"]:
        z = np.load(ROOT / run["predictions_file"])
        m1 = ~np.isnan(z["y_true"][:, 1])
        ap1 = round(float(average_precision_score(z["y_true"][m1, 1].astype(int), z["probs"][m1, 1])), 4)
        roc1 = round(float(roc_auc_score(z["y_true"][m1, 1].astype(int), z["probs"][m1, 1])), 4)
        bev_repro.append({
            "seed": run["seed"], "ckpt": run["checkpoint"], "sha256": _sha(ROOT / run["checkpoint"]),
            "recomputed_y1_pr": ap1, "recomputed_y1_roc": roc1, "reload_diff": run["reload_max_abs_diff"],
        })

    cam_run = uni_sum["mm6_experiments"]["mm6_camera_only"]
    z_cam = np.load(ROOT / cam_run["predictions_file"])
    m1c = ~np.isnan(z_cam["y_true"][:, 1])
    cam_ap1 = round(float(average_precision_score(z_cam["y_true"][m1c, 1].astype(int), z_cam["probs"][m1c, 1])), 4)

    all11_run = uni_sum["all11_sensor_experiments"]["all11_lidar2d_power_gps_gated_tcn"]
    z_a11 = np.load(ROOT / all11_run["predictions_file"])
    m1a = ~np.isnan(z_a11["y_true"][:, 1])
    a11_ap1 = round(float(average_precision_score(z_a11["y_true"][m1a, 1].astype(int), z_a11["probs"][m1a, 1])), 4)

    # Earlier V1 checkpoints: power_gru_s0 & gps_gru_s0 under results/real_data/multimodal_6_scenarios/
    v1_pwr_m = json.loads((ROOT / "results/real_data/multimodal_6_scenarios/power_gru_s0/metrics.json").read_text())
    v1_gps_m = json.loads((ROOT / "results/real_data/multimodal_6_scenarios/gps_gru_s0/metrics.json").read_text())
    v1_pwr_dir = list((ROOT / "results/real_data/multimodal_6_scenarios/power_gru_s0").glob("*.pt"))
    v1_gps_dir = list((ROOT / "results/real_data/multimodal_6_scenarios/gps_gru_s0").glob("*.pt"))

    return {
        "1_mm6_gated_tcn_phase22": {
            "mean_y1_pr_auc": round(float(np.mean([r["recomputed_y1_pr"] for r in mm6_repro])), 4),
            "seeds": mm6_repro,
            "split": "multimodal_6_scenarios_v2 ([17,25]/[20,28]/[21,24])",
        },
        "2_lidar2d_bev_cnn_gru_phase22": {
            "mean_y1_pr_auc": round(float(np.mean([r["recomputed_y1_pr"] for r in bev_repro])), 4),
            "seeds": bev_repro,
            "split": "lidar2d_cache ([25,26,29]/[28]/[24,27])",
        },
        "3_camera_only_phase22": {
            "recomputed_y1_pr_auc": cam_ap1,
            "ckpt": cam_run["checkpoint"], "sha256": _sha(ROOT / cam_run["checkpoint"]),
            "split": "multimodal_6_scenarios_v2 ([17,25]/[20,28]/[21,24])",
        },
        "4_power_only_v1_vs_phase22": {
            "v1_y1_pr_auc": round(float(v1_pwr_m["overall"]["y_1"]["pr_auc"]), 4),
            "v1_y1_roc_auc": round(float(v1_pwr_m["overall"]["y_1"]["roc_auc"]), 4),
            "v1_pt_files": [str(p.relative_to(ROOT)) for p in v1_pwr_dir],
            "phase22_mm6_y1_pr": uni_sum["mm6_experiments"]["mm6_power_only"]["combined_test"]["y_1"]["pr_auc"],
            "phase22_all11_y1_pr": uni_sum["all11_sensor_experiments"]["all11_power_only"]["combined_test"]["y_1"]["pr_auc"],
        },
        "5_gps_only_v1": {
            "v1_y1_pr_auc": round(float(v1_gps_m["overall"]["y_1"]["pr_auc"]), 4),
            "v1_y1_roc_auc": round(float(v1_gps_m["overall"]["y_1"]["roc_auc"]), 4),
            "v1_s21_y1_roc_auc": round(float(v1_gps_m["per_scenario"]["s21"]["y_1"]["roc_auc"]), 4),
            "v1_s24_y1_roc_auc": round(float(v1_gps_m["per_scenario"]["s24"]["y_1"]["roc_auc"]), 4),
            "v1_pt_files": [str(p.relative_to(ROOT)) for p in v1_gps_dir],
            "v1_split": "multimodal_6_scenarios V1 ([17,25]/[20,28]/[21,24])",
        },
        "6_all11_lidar_power_gps_phase22": {
            "recomputed_y1_pr_auc": a11_ap1,
            "ckpt": all11_run["checkpoint"], "sha256": _sha(ROOT / all11_run["checkpoint"]),
            "split": "all_11_scenarios_sensor ([17,18,19,25,26,29]/[20,28]/[21,24,27])",
        },
    }


def audit_data_and_imbalance() -> dict:
    # Inspect processed episodes across all 11 scenarios + columns in interim & processed
    sample_proc = pd.read_pickle(ROOT / "data/processed/real_data/scenario24_episodes.pkl")[0]
    sample_int = pd.read_pickle(ROOT / "data/interim/real_data/scenario24.pkl")
    sample_vis = pd.read_pickle(ROOT / "data/features/real_data/vision_s24.pkl")

    scen_stats = []
    for sid in [17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29]:
        eps = pd.read_pickle(ROOT / f"data/processed/real_data/scenario{sid}_episodes.pkl")
        df = pd.concat(eps, ignore_index=True)
        # Event duration, frequency, inter-event gaps per episode
        durs, gaps = [], []
        total_dur_s = 0.0
        n_ev = 0
        for ep in eps:
            t = ep["t_sec"].to_numpy(float)
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.111
            total_dur_s += float(t[-1] - t[0] + dt) if len(t) > 1 else 0.0
            b = (ep["blocked"].to_numpy() == 1)
            evs = blockage_events(t, b)
            n_ev += len(evs)
            for k, (i0, i1) in enumerate(evs):
                durs.append(float(t[i1] - t[i0] + dt))
                if k > 0:
                    prev_i1 = evs[k - 1][1]
                    gaps.append(float(t[i0] - t[prev_i1]))

        h_stats = {}
        for hcol in REAL_HORIZON_COLS:
            arr = df[hcol].to_numpy(float)
            m = ~np.isnan(arr) & (df["blocked"].to_numpy() == 0)
            n_val = int(m.sum())
            pos = int((arr[m] >= 0.5).sum())
            neg = n_val - pos
            h_stats[hcol] = {
                "valid_onset_rows": n_val, "pos": pos, "neg": neg,
                "prevalence_pct": round(100.0 * pos / max(n_val, 1), 3),
                "neg_pos_ratio": round(neg / max(pos, 1), 2),
            }

        # Check GPS dynamics in scenario (is Unit1 AND Unit2 stationary?)
        g_dx = df["gps_dx_m"].to_numpy(float)
        g_dy = df["gps_dy_m"].to_numpy(float)
        g_ok = df["gps_ok"].to_numpy(float) > 0.5
        gps_dx_span = round(float(np.ptp(g_dx[g_ok])), 4) if g_ok.any() else 0.0
        gps_dy_span = round(float(np.ptp(g_dy[g_ok])), 4) if g_ok.any() else 0.0
        # Boundary crossing check inside split builder
        seq_ids = [int(ep["seq"].iloc[0]) for ep in eps]

        scen_stats.append({
            "scenario_id": sid,
            "n_episodes": len(eps),
            "total_rows": int(len(df)),
            "dt_median_s": round(float(np.median(np.diff(eps[0]["t_sec"].to_numpy(float)))), 4),
            "duration_min": round(total_dur_s / 60.0, 2),
            "n_events": n_ev,
            "events_per_min": round(n_ev / max(total_dur_s / 60.0, 1e-6), 2),
            "event_dur_median_s": round(float(np.median(durs)), 3) if durs else 0.0,
            "event_dur_p90_s": round(float(np.percentile(durs, 90)), 3) if durs else 0.0,
            "inter_event_gap_median_s": round(float(np.median(gaps)), 2) if gaps else None,
            "cam_ok_pct": round(float((df["cam_ok"] > 0.5).mean() * 100), 2),
            "pwr_ok_pct": round(float((df["pwr_valid"] > 0.5).mean() * 100), 2),
            "gps_ok_pct": round(float((df["gps_ok"] > 0.5).mean() * 100), 2),
            "lid_ok_pct": round(float((df["lid_ok"] > 0.5).mean() * 100), 2),
            "gps_dx_span_m": gps_dx_span,
            "gps_dy_span_m": gps_dy_span,
            "pwr_max_mean_valid": round(float(df.loc[df["pwr_valid"] > 0.5, "pwr_max"].mean()), 4),
            "pwr_max_std_valid": round(float(df.loc[df["pwr_valid"] > 0.5, "pwr_max"].std()), 4),
            "yolo_veh_mean": round(float(df.loc[df["cam_ok"] > 0.5, "yolo_veh_cnt"].mean()), 3) if (df["cam_ok"] > 0.5).any() else None,
            "horizons": h_stats,
        })

    # Split-level overlap & independent unit summary for MM6 V2 & ALL11
    split_audits = {}
    for sname in ("multimodal_6_scenarios_v2", "all_11_scenarios_sensor"):
        sdir = ROOT / f"data/splits/real_data/{sname}"
        sp_info = {}
        seen_sids_per_part = {}
        seen_seqs_per_part = {}
        for part in ("train", "val", "test"):
            peps = pd.read_pickle(sdir / f"{part}_episodes.pkl")
            sids_set = sorted({int(e["scenario_id"].iloc[0]) for e in peps})
            seqs_set = sorted({int(e["seq"].iloc[0]) for e in peps})
            rows = sum(len(e) for e in peps)
            # Each contiguous window of stride 1 overlaps T=10 frames; effective uncorrelated blocks (~every 20 frames / 2s or episode count)
            sp_info[part] = {
                "scenario_ids": sids_set,
                "n_independent_scenarios": len(sids_set),
                "n_episodes": len(peps),
                "total_rows": rows,
                "overlapping_windows_stride1": sum(max(0, len(e) - 9) for e in peps),
            }
            seen_sids_per_part[part] = set(sids_set)
            seen_seqs_per_part[part] = set(seqs_set)
        split_audits[sname] = {
            "parts": sp_info,
            "zero_scenario_overlap": (
                len(seen_sids_per_part["train"] & seen_sids_per_part["val"]) == 0
                and len(seen_sids_per_part["train"] & seen_sids_per_part["test"]) == 0
                and len(seen_sids_per_part["val"] & seen_sids_per_part["test"]) == 0
            ),
            "zero_episode_overlap": (
                len(seen_seqs_per_part["train"] & seen_seqs_per_part["val"]) == 0
                and len(seen_seqs_per_part["train"] & seen_seqs_per_part["test"]) == 0
                and len(seen_seqs_per_part["val"] & seen_seqs_per_part["test"]) == 0
            ),
        }

    return {
        "schema_columns": {
            "interim_s24_cols": list(sample_int.columns),
            "vision_s24_cols": list(sample_vis.columns),
            "processed_s24_cols": list(sample_proc.columns),
        },
        "per_scenario": scen_stats,
        "splits": split_audits,
    }


def main():
    base = audit_baselines()
    data = audit_data_and_imbalance()
    out = {"baselines": base, "data_audit": data}
    atomic_write_json(out, OUT / "phase24_baseline_and_data_audit.json")
    print("=== BASELINES REPRODUCED ===")
    print(json.dumps(base, indent=2))
    print("\n=== SPLIT AUDITS ===")
    print(json.dumps(data["splits"], indent=2))
    print("\n=== PER SCENARIO COMPACT ===")
    for s in data["per_scenario"]:
        h1 = s["horizons"]["y_1"]
        print(
            f"s{s['scenario_id']:02d} | eps={s['n_episodes']:2d} rows={s['total_rows']:6d} dur={s['duration_min']:5.1f}m | "
            f"evs={s['n_events']:3d} ({s['events_per_min']:.2f}/m, med_dur={s['event_dur_median_s']:.2f}s) | "
            f"y1_pos={h1['pos']:4d} ({h1['prevalence_pct']:5.2f}%, 1:{h1['neg_pos_ratio']}) | "
            f"cam/pwr/gps/lid={s['cam_ok_pct']:.0f}/{s['pwr_ok_pct']:.0f}/{s['gps_ok_pct']:.0f}/{s['lid_ok_pct']:.0f}% | "
            f"gps_span=({s['gps_dx_span_m']},{s['gps_dy_span_m']})m pwr_mean={s['pwr_max_mean_valid']}"
        )


if __name__ == "__main__":
    main()
