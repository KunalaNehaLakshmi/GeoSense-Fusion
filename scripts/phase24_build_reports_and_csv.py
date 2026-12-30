"""Phase 24 CSV & Summary Builder: reads all verified Phase 24 JSON results and generates
reports/PHASE24_ABLATION_RESULTS.csv + compact verified summary JSON for report accuracy.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
P24 = ROOT / "results/real_data/phase24"
REPORTS = ROOT / "reports"


def _add_row(rows: list, exp_group: str, track: str, name: str, seed_info: str,
             val_y1: float | None, test_y1: float | None, test_roc1: float | None,
             test_f1_1: float | None, s21_y1: float | None, s24_y1: float | None,
             s27_y1: float | None, ece_1: float | None, fa_min: float | None, decision: str) -> None:
    rows.append({
        "experiment_group": exp_group,
        "track": track,
        "model_or_variant": name,
        "seeds": seed_info,
        "val_y1_pr_auc": val_y1 if val_y1 is not None else "",
        "test_y1_pr_auc": test_y1 if test_y1 is not None else "",
        "test_y1_roc_auc": test_roc1 if test_roc1 is not None else "",
        "test_y1_f1": test_f1_1 if test_f1_1 is not None else "",
        "s21_y1_pr_auc": s21_y1 if s21_y1 is not None else "",
        "s24_y1_pr_auc": s24_y1 if s24_y1 is not None else "",
        "s27_y1_pr_auc": s27_y1 if s27_y1 is not None else "",
        "test_y1_ece": ece_1 if ece_1 is not None else "",
        "handoff_fa_per_min": fa_min if fa_min is not None else "",
        "status_decision": decision,
    })


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows = []

    base = json.loads((P24 / "phase24_baseline_and_data_audit.json").read_text())
    e12 = json.loads((P24 / "exp1_2/exp1_2_summary.json").read_text())
    e34a = json.loads((P24 / "exp3_4a/exp3_4a_summary.json").read_text())
    e4b5 = json.loads((P24 / "exp4b_5/exp4b_5_summary.json").read_text())
    e67 = json.loads((P24 / "exp6_7/exp6_7a_summary.json").read_text())
    ms = json.loads((P24 / "finalists/multiseed_final_summary.json").read_text())

    # Baselines (Phase 24A)
    b = base["baselines"]
    _add_row(rows, "0_baseline", "MM6_Multimodal", "mm6_all_gated_tcn_d48_p22", "0,1,2",
             None, b["1_mm6_gated_tcn_phase22"]["mean_y1_pr_auc"], None, None, None, None, None, None, None, "Baseline (Retained Ref)")
    _add_row(rows, "0_baseline", "LiDAR2D", "lidar2d_bev_cnn_gru_p22", "0,1,2",
             None, b["2_lidar2d_bev_cnn_gru_phase22"]["mean_y1_pr_auc"], None, None, None, None, None, None, None, "Baseline (Champion 2D LiDAR)")
    _add_row(rows, "0_baseline", "MM6_Camera", "mm6_camera_only_p22", "0",
             None, b["3_camera_only_phase22"]["recomputed_y1_pr_auc"], None, None, None, None, None, None, None, "Baseline")
    _add_row(rows, "0_baseline", "MM6_Power_V1", "power_gru_v1_s0", "0",
             None, b["4_power_only_v1_vs_phase22"]["v1_y1_pr_auc"], b["4_power_only_v1_vs_phase22"]["v1_y1_roc_auc"], None,
             None, None, None, None, None, "Baseline (Failure Mode)")
    _add_row(rows, "0_baseline", "MM6_Power_P22", "mm6_power_only_p22", "0",
             None, b["4_power_only_v1_vs_phase22"]["phase22_mm6_y1_pr"], None, None, None, None, None, None, None, "Baseline")
    _add_row(rows, "0_baseline", "ALL11_Power_P22", "all11_power_only_p22", "0",
             None, b["4_power_only_v1_vs_phase22"]["phase22_all11_y1_pr"], None, None, None, None, None, None, None, "Baseline")
    _add_row(rows, "0_baseline", "MM6_GPS_V1", "gps_gru_v1_s0", "0",
             None, b["5_gps_only_v1"]["v1_y1_pr_auc"], b["5_gps_only_v1"]["v1_y1_roc_auc"], None,
             None, None, None, None, None, "Baseline (Static Shortcut)")
    _add_row(rows, "0_baseline", "ALL11_Sensor", "all11_lidar2d_power_gps_p22", "0",
             None, b["6_all11_lidar_power_gps_phase22"]["recomputed_y1_pr_auc"], None, None,
             None, None, None, None, None, "Baseline")

    # Exp 1: Diversity & Overlap
    for r in e12["exp1_diversity_overlap"]:
        ps = r["per_scenario_test"]
        m1 = r["test_metrics"]["y_1"]
        _add_row(rows, "1_diversity_overlap", "ALL11_or_MM6", r["name"], "0",
                 r["val_y1_pr_auc"], m1["pr_auc"], m1["roc_auc"], m1["f1"],
                 ps["s21"]["y_1"]["pr_auc"] if "s21" in ps else None,
                 ps["s24"]["y_1"]["pr_auc"] if "s24" in ps else None,
                 ps["s27"]["y_1"]["pr_auc"] if "s27" in ps else None,
                 m1["ece"], r["handoff_test"]["fa_per_min"], "Diagnostic")

    # Exp 2: Imbalance
    for r in e12["exp2_imbalance"]:
        ps = r["per_scenario_test"]
        m1 = r["test_metrics"]["y_1"]
        dec = "Val Winner (Retained)" if r["name"] == "imb_bal_sampler_25" else ("Runner-Up" if r["name"] == "imb_focal_2.0" else "Ablated")
        _add_row(rows, "2_imbalance", "MM6_Multimodal", r["name"], "0",
                 r["val_y1_pr_auc"], m1["pr_auc"], m1["roc_auc"], m1["f1"],
                 ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"], None,
                 m1["ece"], r["handoff_test"]["fa_per_min"], dec)

    # Exp 3: 64-beam power (MM6 & ALL11)
    for tag in ("mm6", "all11"):
        for r in e34a[tag]:
            ps = r["per_scenario_test"]
            m1 = r["test_metrics"]["y_1"]
            dec = "Winner (Retained)" if r["name"] in ("mm6_pwr64_cnn_tcn", "all11_pwr64_hybrid_tcn") else "Ablated"
            _add_row(rows, f"3_power64_{tag}", f"{tag.upper()}_Power", r["name"], "0",
                     r["val_y1_pr_auc"], m1["pr_auc"], m1["roc_auc"], m1["f1"],
                     ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"],
                     ps["s27"]["y_1"]["pr_auc"] if "s27" in ps else None,
                     m1["ece"], None, dec)

    # Exp 4A: GPS ablation
    for r in e34a["exp4a_gps_ablation"]:
        ps = r["per_scenario_test"]
        m1 = r["test_metrics"]["y_1"]
        dec = "Retained (Zero Static GPS)" if "zeroed" in r["name"] or "drop_gps" in r["name"] else "Ref"
        _add_row(rows, "4a_gps_diagnosis", "Multimodal", r["name"], "0",
                 r["val_y1_pr_auc"], m1["pr_auc"], m1["roc_auc"], m1["f1"],
                 ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"],
                 ps["s27"]["y_1"]["pr_auc"] if "s27" in ps else None,
                 m1["ece"], None, dec)

    # Exp 4B: 2D LiDAR
    for r in e4b5["exp4b_lidar2d"]:
        m1 = r["combined_test"]["y_1"]
        dec = "Retained Baseline (Multi-Seed Winner)" if r["name"] == "l2d_bev_cnn_gru" else ("Rejected in 3-Seed" if r["name"] == "l2d_bev_attn_gru" else "Ablated")
        _add_row(rows, "4b_lidar2d", "LiDAR2D", r["name"], "0",
                 r["val_y1_pr_auc"], m1["pr_auc"], m1["roc_auc"], m1["f1"],
                 None, r["s24_test"]["y_1"]["pr_auc"], r["s27_test"]["y_1"]["pr_auc"],
                 m1["ece"], r["handoff"]["combined"]["fa_per_min"], dec)

    # Exp 5B: Camera Sequence
    for r in e4b5["exp5b_camera_seq"]:
        ps = r["per_scenario_test"]
        m1 = r["test_metrics"]["y_1"]
        dec = "Winner (Retained)" if r["name"] == "cam_p24_transformer" else "Ablated"
        _add_row(rows, "5b_camera_seq", "MM6_Camera", r["name"], "0",
                 r["val_y1_pr_auc"], m1["pr_auc"], m1["roc_auc"], m1["f1"],
                 ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"], None,
                 m1["ece"], None, dec)

    # Exp 6 & 7A: Fusion / Regularization / ALL11
    for r in e67["exp6_mm6"]:
        ps = r["per_scenario_test"]
        m1 = r["test_metrics"]["y_1"]
        _add_row(rows, "6_mm6_fusion_reg", "MM6_Multimodal", r["name"], "0",
                 r["val_y1_pr_auc"], m1["pr_auc"], m1["roc_auc"], m1["f1"],
                 ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"], None,
                 m1["ece"], r["handoff_test"]["fa_per_min"], "Diagnostic")
    for r in e67["exp7a_all11"]:
        ps = r["per_scenario_test"]
        m1 = r["test_metrics"]["y_1"]
        _add_row(rows, "7a_all11_fusion", "ALL11_Sensor", r["name"], "0",
                 r["val_y1_pr_auc"], m1["pr_auc"], m1["roc_auc"], m1["f1"],
                 ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"], ps["s27"]["y_1"]["pr_auc"],
                 m1["ece"], r["handoff_test"]["fa_per_min"], "Tested")

    # Multi-Seed Confirmations
    for k, block in ms.items():
        agg = block["agg"]
        y1 = agg["y_1"]
        dec = "RETAINED (3-Seed Verified)" if k in ("mm6_p24_bal25_gpszero", "cam_p24_tfenc", "all11_pwr64_hybrid_tcn") else ("REJECTED (Unstable 3-Seed)" if k == "l2d_bev_attn_gru" else "Mixed (High Val Variance)")
        _add_row(rows, "7b_multiseed_3seed_mean", k, f"{k}_3seed_mean", "0,1,2",
                 agg["val_y1_mean"], y1["pr_auc_mean"], y1["roc_auc_mean"], y1["f1_mean"],
                 y1.get("s21_pr_auc_mean"), y1.get("s24_pr_auc_mean"), y1.get("s27_pr_auc_mean"),
                 y1["ece_mean"], agg.get("fa_per_min_mean"), dec)

    csv_path = REPORTS / "PHASE24_ABLATION_RESULTS.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} verified rows to {csv_path}")
    print("\n=== MULTI-SEED FINALIST AGGREGATES ===")
    print(json.dumps({k: v["agg"] for k, v in ms.items()}, indent=2))


if __name__ == "__main__":
    main()
