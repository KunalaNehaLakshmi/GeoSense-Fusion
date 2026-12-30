"""Compile Phase 26 verified CSV deliverables cleanly from saved JSON artifacts & ledger."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P26 = ROOT / "results/real_data/phase26"
REPORTS = ROOT / "reports"
LEDGER = ROOT / "results/experiment_ledger.csv"


def _load(rel: str) -> dict:
    p = P26 / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    p01 = _load("p0_p1_audit.json")
    p234 = _load("phase2_3_4/phase2_3_4_results.json")
    p5 = _load("phase5_cnn/phase5_cnn_results.json")
    p6 = _load("phase6_7_8/phase6_power_results.json")
    p7 = _load("phase6_7_8/phase7_lidar_fusion_results.json")
    p8 = _load("phase6_7_8/phase8_coverage_loso.json")
    p912 = _load("phase9_to_12/phase9_to_12_results.json")
    p4_fin = _load("phase2_3_4/p4_champion_final_eval.json")

    model_rows = []
    event_rows = []

    def _add_model(phase: str, track: str, name: str, split: str, seed: int | str, val_y1, y05, y1, y2, roc1=None, f1=None, ece=None, lt05=None, lt051=None, lt12=None, notes=""):
        model_rows.append({
            "phase": phase, "track": track, "model": name, "split": split, "seed": seed,
            "val_y1_pr_auc": val_y1, "test_y05_pr_auc": y05, "test_y1_pr_auc": y1, "test_y2_pr_auc": y2,
            "test_y1_roc_auc": roc1, "test_y1_f1": f1, "test_y1_ece": ece,
            "lt_lt05s": lt05, "lt_05_1s": lt051, "lt_1_2s": lt12, "notes": notes,
        })

    # Phase 0-1 baseline reproduction
    for b in p01.get("phase0_reproduction", {}).get("baselines_7", []):
        _add_model(b.get("phase", "phase22_25_ref"), b.get("calibration", ""), b["name"], b.get("split", "test"), ",".join(str(s) for s in b.get("seeds", [])),
                   None, b.get("recomputed_y05_mean"), b.get("recomputed_y1_mean"), None, notes="Reproduced from frozen baseline checkpoint/preds")

    # Phase 2-4
    for mname, r in p234.get("arch_7_seed0", {}).items():
        tm = r["test_metrics"]; lt = r["lead_time_3b"]
        _add_model("phase2_3", "cam_traj_T10", mname, "mm6_v2", 0,
                   r["val_y1_pr"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                   tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"],
                   lt["<0.5s"]["frame_recall"], lt["0.5-1s"]["frame_recall"], lt["1-2s"]["frame_recall"])
        ho = r.get("handoff_test", {}); fa = r.get("recall_at_fa", {})
        event_rows.append({
            "phase": "phase2_3", "model": mname, "split": "mm6_v2_test", "n_events": ho.get("n_events"),
            "n_success": ho.get("n_success"), "n_late": ho.get("n_late"), "n_missed": ho.get("n_missed"),
            "detection_rate": ho.get("detection_rate"), "fa_per_min": ho.get("fa_per_min"),
            "outage_reduction_pct_sim": ho.get("outage_reduction_pct"),
            "recall_at_2fa_min": fa.get("fa_le_2_per_min", {}).get("frame_recall"),
            "recall_at_6fa_min": fa.get("fa_le_6_per_min", {}).get("frame_recall"),
            "lt_0_05s": lt["<0.5s"]["frame_recall"], "lt_05_1s": lt["0.5-1s"]["frame_recall"], "lt_1_2s": lt["1-2s"]["frame_recall"],
        })

    for mname, agg in p234.get("multiseed", {}).items():
        _add_model("phase4_ms3", "traj_winner", mname, "mm6_v2", "0,1,2",
                   agg["val_y1_mean"], agg["y05_mean"], agg["y1_mean"], agg["y2_mean"],
                   lt05=agg["lt_lt05_mean"], lt051=agg["lt_05_1_mean"], lt12=agg["lt_1_2_mean"],
                   notes=f"T={agg['T']}, y1_std={agg['y1_std']}")

    # Phase 5
    seen_p5 = set()
    for r in p5.get("seed0_runs", []) + p5.get("winner_3seed_runs", []):
        k = (r["name"], r["seed"])
        if k in seen_p5:
            continue
        seen_p5.add(k)
        tm = r["test_metrics"]; lt = r["lead_time_3b"]
        _add_model("phase5_cnn", "e2e_cnn", r["name"], "mm6_v2", r["seed"],
                   r["val_y1_pr"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                   tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"],
                   lt["<0.5s"]["frame_recall"], lt.get("0.5-1s", {}).get("frame_recall"), lt.get("1-2s", {}).get("frame_recall"),
                   notes=r.get("backbone", ""))

    # Phase 6 Power-64
    for m_key in ("p25_runs", "p26_runs"):
        for r in p6.get(m_key, []):
            tm = r["test"]; vm = r["val"]
            _add_model("phase6_pwr", "power64", r["name"], "all11", r["seed"],
                       vm["y_1"]["pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                       tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"])

    # Phase 7 LiDAR + Cam Fusion
    for m_key, rlist in p7.get("lidar2d_runs", {}).items():
        for r in rlist:
            tm = r["test"]; vm = r["val"]
            _add_model("phase7_l2d", "lidar2d", m_key, "25_26_29->28->24_27", r["seed"],
                       vm["y_1"]["pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                       tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"])
    for m_key, rlist in p7.get("cam_lidar_power_fusion", {}).items():
        for r in rlist:
            tm = r["test"].get("by_horizon", r["test"]); vm = r["val"].get("by_horizon", r["val"])
            _add_model("phase7_fus", "cam_l2d_pwr", m_key, m_key, r["seed"],
                       vm["y_1"]["pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                       tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"])

    # Phase 10-12
    for r in p912.get("phase10_loss_tolerance_cal", []):
        tm = r["test"]["by_horizon"]; vm = r["val"]["by_horizon"]
        _add_model("phase10_loss", "loss_cal", r["tag"], "mm6_v2", r["seed"],
                   vm["y_1"]["pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                   tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"],
                   notes=f"pre_ece={r['val_ece_pre_platt']}")
    for r in p912.get("phase11_7subsets", []):
        tm = r["test"]["by_horizon"]; vm = r["val"]["by_horizon"]; lt = r["test"]["lead_time_4bucket"]
        _add_model("phase11_sub", "7subset", r["tag"], "mm6_v2", r["seed"],
                   vm["y_1"]["pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                   tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"],
                   lt.get("<0.5s", {}).get("frame_recall"), lt.get("0.5-1s", {}).get("frame_recall"), lt.get("1-1.5s", {}).get("frame_recall"))
    for wname, agg in p912.get("phase11_multiseed", {}).items():
        tm = agg["test_ensemble"]["by_horizon"]; vm = agg["val_ensemble"]["by_horizon"]; ho = agg["test_ensemble"]["handoff"]
        lt = agg["test_ensemble"]["lead_time_4bucket"]; fa = agg["test_ensemble"]["fa_targets"]
        _add_model("phase11_ens3", "ensemble3", f"{wname}_ens3", "mm6_v2", "0,1,2",
                   vm["y_1"]["pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                   tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"],
                   lt.get("<0.5s", {}).get("frame_recall"), lt.get("0.5-1s", {}).get("frame_recall"), lt.get("1-1.5s", {}).get("frame_recall"),
                   notes=f"3-seed ensemble mean_y1={agg['y1_test_mean']}±{agg['y1_test_std']}")
        event_rows.append({
            "phase": "phase11_ens3", "model": f"{wname}_ens3", "split": "mm6_v2_test", "n_events": ho.get("n_events"),
            "n_success": ho.get("n_success"), "n_late": ho.get("n_late"), "n_missed": ho.get("n_missed"),
            "detection_rate": ho.get("detection_rate"), "fa_per_min": ho.get("fa_per_min"),
            "outage_reduction_pct_sim": ho.get("outage_reduction_pct"),
            "recall_at_2fa_min": fa.get("fa_le_2_per_min", {}).get("frame_recall"),
            "recall_at_6fa_min": fa.get("fa_le_6_per_min", {}).get("frame_recall"),
            "lt_0_05s": lt.get("<0.5s", {}).get("frame_recall"), "lt_05_1s": lt.get("0.5-1s", {}).get("frame_recall"), "lt_1_2s": lt.get("1-1.5s", {}).get("frame_recall"),
        })

    ho_lock = p912.get("phase12_locked_holdout_18_29", {})
    if ho_lock.get("evaluated"):
        for kname in ("full_geom_fusion", "cam_traj_only"):
            res = ho_lock[kname]; tm = res["by_horizon"]; ho = res["handoff"]; lt = res["lead_time_4bucket"]; fa = res["fa_targets"]
            _add_model("phase12_locked", "locked_18_29", f"{kname}_ens3", "locked_18_29", "0,1,2",
                       None, tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                       tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"],
                       lt.get("<0.5s", {}).get("frame_recall"), lt.get("0.5-1s", {}).get("frame_recall"), lt.get("1-1.5s", {}).get("frame_recall"),
                       notes=f"s18={res['per_scenario_y1'].get('s18',{}).get('pr_auc')}, s29={res['per_scenario_y1'].get('s29',{}).get('pr_auc')}")
            event_rows.append({
                "phase": "phase12_locked", "model": f"{kname}_ens3", "split": "locked_holdout_18_29",
                "n_events": ho.get("n_events"), "n_success": ho.get("n_success"), "n_late": ho.get("n_late"), "n_missed": ho.get("n_missed"),
                "detection_rate": ho.get("detection_rate"), "fa_per_min": ho.get("fa_per_min"),
                "outage_reduction_pct_sim": ho.get("outage_reduction_pct"),
                "recall_at_2fa_min": fa.get("fa_le_2_per_min", {}).get("frame_recall"),
                "recall_at_6fa_min": fa.get("fa_le_6_per_min", {}).get("frame_recall"),
                "lt_0_05s": lt.get("<0.5s", {}).get("frame_recall"), "lt_05_1s": lt.get("0.5-1s", {}).get("frame_recall"), "lt_1_2s": lt.get("1-1.5s", {}).get("frame_recall"),
            })

    if p4_fin:
        for sp_k, res in (("mm6_v2_test", p4_fin.get("test")), ("locked_18_29", p4_fin.get("locked_holdout_18_29", {}).get("p4_champion_ens3"))):
            if not res:
                continue
            tm = res["by_horizon"]; vm = p4_fin["val"]["by_horizon"]; ho = res["handoff"]; lt = res["lead_time_4bucket"]; fa = res["fa_targets"]
            _add_model("phase26_champion", "ensemble3", "p26_geom_fusion_p4_ens3", sp_k, "0,1,2",
                       vm["y_1"]["pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_2"]["pr_auc"],
                       tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"],
                       lt.get("<0.5s", {}).get("frame_recall"), lt.get("0.5-1s", {}).get("frame_recall"), lt.get("1-1.5s", {}).get("frame_recall"),
                       notes=f"s18/s21={res['per_scenario_y1'].get('s18', res['per_scenario_y1'].get('s21', {})).get('pr_auc')}, s29/s24={res['per_scenario_y1'].get('s29', res['per_scenario_y1'].get('s24', {})).get('pr_auc')}")
            event_rows.append({
                "phase": "phase26_champion", "model": "p26_geom_fusion_p4_ens3", "split": sp_k,
                "n_events": ho.get("n_events"), "n_success": ho.get("n_success"), "n_late": ho.get("n_late"), "n_missed": ho.get("n_missed"),
                "detection_rate": ho.get("detection_rate"), "fa_per_min": ho.get("fa_per_min"),
                "outage_reduction_pct_sim": ho.get("outage_reduction_pct"),
                "recall_at_2fa_min": fa.get("fa_le_2_per_min", {}).get("frame_recall"),
                "recall_at_6fa_min": fa.get("fa_le_6_per_min", {}).get("frame_recall"),
                "lt_0_05s": lt.get("<0.5s", {}).get("frame_recall"), "lt_05_1s": lt.get("0.5-1s", {}).get("frame_recall"), "lt_1_2s": lt.get("1-1.5s", {}).get("frame_recall"),
            })

    pd.DataFrame(model_rows).to_csv(REPORTS / "PHASE26_MODEL_COMPARISON.csv", index=False)
    pd.DataFrame(event_rows).to_csv(REPORTS / "PHASE26_EVENT_LEVEL_EVALUATION.csv", index=False)
    if LEDGER.exists():
        pd.read_csv(LEDGER).to_csv(REPORTS / "PHASE26_EXPERIMENT_REGISTRY.csv", index=False)
    print(f"Compiled {len(model_rows)} model rows and {len(event_rows)} event rows cleanly.", flush=True)


if __name__ == "__main__":
    main()
