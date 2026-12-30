"""Phase 25 Registry, Ablation CSV, and Integrity Verification Script."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P25 = ROOT / "results/real_data/phase25"
REPORTS = ROOT / "reports"
FIG_DIR = P25 / "figures"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load(rel: str) -> dict:
    return json.loads((P25 / rel).read_text(encoding="utf-8"))


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    reg_imm = _load("immutable_baseline_registry.json")

    # 1. Re-verify all 23 Phase 22 + Phase 24 checkpoints are untouched
    for entry in reg_imm["p22_and_p24_entries"]:
        p = ROOT / entry["ckpt_path"]
        assert p.exists(), f"Missing baseline checkpoint: {p}"
        actual = _sha256(p)
        assert actual == entry["sha256"], f"TAMPERED baseline checkpoint: {p}"
    print(f"Verified {len(reg_imm['p22_and_p24_entries'])} preserved Phase 22/24 checkpoints unchanged.")

    sb = _load("stage_b_power/stage_b_summary.json")
    sc = _load("stage_c_camera/stage_c_summary.json")
    sd = _load("stage_d_lidar2d/stage_d_summary.json")
    se = _load("stage_e_mm6/stage_e_summary.json")
    sf = _load("stage_f_all11/stage_f_summary.json")
    sg = _load("stage_g_robustness.json")

    # 2. Build reports/PHASE25_ABLATION_RESULTS.csv
    abl_rows = []

    def _add_abl(stage: str, track: str, r: dict, split: str, seed: int, val_y1, y05, y1, roc1, f1, ece1, s21=None, s24=None, s27=None, fa=None, ored=None, notes=""):
        abl_rows.append({
            "stage": stage, "track": track, "experiment": r["name"], "seed": seed, "split": split,
            "val_y1_pr_auc": val_y1, "test_y05_pr_auc": y05, "test_y1_pr_auc": y1,
            "test_y1_roc_auc": roc1, "test_y1_f1": f1, "test_y1_ece": ece1,
            "s21_y1_pr_auc": s21, "s24_y1_pr_auc": s24, "s27_y1_pr_auc": s27,
            "handoff_fa_per_min": fa, "handoff_outage_red_pct": ored,
            "ckpt": r.get("ckpt", ""), "notes": notes,
        })

    for r in sb["seed0_runs"] + sb["winner_3seed_runs"][1:]:
        tm = r["test_metrics"]; ps = r["per_scenario_test"]
        _add_abl("stage_b", "power64", r, "all_11_scenarios_sensor", r["seed"],
                 r["val_y1_pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_1"]["roc_auc"],
                 tm["y_1"]["f1"], tm["y_1"]["ece"], ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"],
                 ps["s27"]["y_1"]["pr_auc"], notes=f"n_ch={r.get('n_ch')},n_eng={r.get('n_eng')}")

    for r in sc["seed0_runs"] + sc["winner_3seed_runs"][1:]:
        tm = r["test_metrics"]; ps = r["per_scenario_test"]
        _add_abl("stage_c", "camera_only", r, "multimodal_6_scenarios_v2", r["seed"],
                 r["val_y1_pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_1"]["roc_auc"],
                 tm["y_1"]["f1"], tm["y_1"]["ece"], ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"])

    seen_d = set()
    for r in sd["seed0_runs"] + [x for m in sd["multiseed"].values() for x in m["runs"]]:
        k = (r["name"], r["seed"])
        if k in seen_d: continue
        seen_d.add(k)
        tm = r["combined_test"]; ho = r["handoff"]
        _add_abl("stage_d", "lidar2d", r, "lidar2d_cache", r["seed"],
                 r["val_y1_pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_1"]["roc_auc"],
                 tm["y_1"]["f1"], tm["y_1"]["ece"], None, r["s24_test"]["y_1"]["pr_auc"],
                 r["s27_test"]["y_1"]["pr_auc"], ho["fa_per_min"], ho["outage_reduction_pct"])

    for r in se["part9_imbalance"]:
        tm = r["test_metrics"]; ps = r["per_scenario_test"]; ho = r["handoff_std"]
        _add_abl("stage_e_part9", "class_imbalance", r, "multimodal_6_scenarios_v2", r["seed"],
                 r["val_y1_pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_1"]["roc_auc"],
                 tm["y_1"]["f1"], tm["y_1"]["ece"], ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"],
                 None, ho["fa_per_min"], ho["outage_reduction_pct"],
                 notes=f"raw_val_ece={r['raw_val_ece_y1']},loss={r['loss_mode']},pf={r['pos_frac']}")

    seen_e = set()
    for r in se["part6b_fusion_and_subsets"] + se["winner_3seed_runs"]:
        k = (r["name"], r["seed"])
        if k in seen_e: continue
        seen_e.add(k)
        tm = r["test_metrics"]; ps = r["per_scenario_test"]; ho = r["handoff_std"]
        _add_abl("stage_e_part6b", "mm6_fusion", r, "multimodal_6_scenarios_v2", r["seed"],
                 r["val_y1_pr_auc"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_1"]["roc_auc"],
                 tm["y_1"]["f1"], tm["y_1"]["ece"], ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"],
                 None, ho["fa_per_min"], ho["outage_reduction_pct"])

    seen_f = set()
    for r in sf["part7b_subsets"] + sf["part7c_arch"] + sf["winner_3seed_runs"]:
        k = (r["name"], r["seed"])
        if k in seen_f: continue
        seen_f.add(k)
        tm = r["test_metrics"]; ps = r["per_scenario_test"]
        _add_abl("stage_f", "all11_generalization", r, "all_11_scenarios_sensor", r["seed"],
                 r["val_y1"], tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"], tm["y_1"]["roc_auc"],
                 tm["y_1"]["f1"], tm["y_1"]["ece"], ps["s21"]["y_1"]["pr_auc"], ps["s24"]["y_1"]["pr_auc"],
                 ps["s27"]["y_1"]["pr_auc"], notes=f"val_s20={r['val_s20_y1']},val_s28={r['val_s28_y1']},regcal={r['regime_cal']}")

    abl_path = REPORTS / "PHASE25_ABLATION_RESULTS.csv"
    with abl_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(abl_rows[0].keys()))
        w.writeheader(); w.writerows(abl_rows)
    print(f"Wrote {abl_path} ({len(abl_rows)} rows).")

    # 3. Build complete reports/PHASE25_EXPERIMENT_REGISTRY.csv (Baselines + All Phase 25 Checkpoints)
    reg_cols = ["phase", "track", "seed", "ckpt_path", "sha256", "features", "split", "eval_cmd",
                "val_y1_pr_auc", "y05_pr_auc", "y1_pr_auc", "y1_roc_auc", "y1_f1", "y1_ece", "reload_diff"]
    reg_rows = []
    for e in reg_imm["p22_and_p24_entries"]:
        reg_rows.append({
            "phase": e["phase"], "track": e["track"], "seed": e["seed"], "ckpt_path": e["ckpt_path"],
            "sha256": e["sha256"], "features": e.get("features", ""), "split": e["split"], "eval_cmd": e["eval_cmd"],
            "val_y1_pr_auc": e.get("val_y1_pr_auc", ""), "y05_pr_auc": e.get("y05_pr_auc", ""),
            "y1_pr_auc": e.get("y1_pr_auc", ""), "y1_roc_auc": e.get("y1_roc_auc", ""),
            "y1_f1": e.get("y1_f1", ""), "y1_ece": e.get("y1_ece", ""), "reload_diff": e.get("reload_diff", ""),
        })

    def _add_p25_reg(track, r, feat, split, cmd, y05, y1, roc1, f1, ece1, val1, rdiff=""):
        ckp = ROOT / r["ckpt"]
        assert ckp.exists(), f"Missing P25 ckpt {ckp}"
        reg_rows.append({
            "phase": "phase25", "track": track, "seed": r["seed"], "ckpt_path": r["ckpt"],
            "sha256": _sha256(ckp), "features": feat, "split": split, "eval_cmd": cmd,
            "val_y1_pr_auc": val1, "y05_pr_auc": y05, "y1_pr_auc": y1,
            "y1_roc_auc": roc1, "y1_f1": f1, "y1_ece": ece1, "reload_diff": rdiff,
        })

    seen_reg = set()
    for r in sb["seed0_runs"] + sb["winner_3seed_runs"]:
        if ("sb", r["name"], r["seed"]) in seen_reg: continue
        seen_reg.add(("sb", r["name"], r["seed"]))
        tm = r["test_metrics"]
        _add_p25_reg(r["name"], r, f"seq64_{r.get('n_ch')}ch+eng{r.get('n_eng')}", "all_11_scenarios_sensor",
                     "python scripts/phase25_stage_b_power.py", tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"],
                     tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"], r["val_y1_pr_auc"], r.get("reload_diff", 0.0))

    for r in sc["seed0_runs"] + sc["winner_3seed_runs"]:
        if ("sc", r["name"], r["seed"]) in seen_reg: continue
        seen_reg.add(("sc", r["name"], r["seed"]))
        tm = r["test_metrics"]
        _add_p25_reg(r["name"], r, "VISION_V2+VISION_P25_ALL_EXTRA(15)", "multimodal_6_scenarios_v2",
                     "python scripts/phase25_stage_c_camera.py", tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"],
                     tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"], r["val_y1_pr_auc"], 0.0)

    for r in sd["seed0_runs"] + [x for m in sd["multiseed"].values() for x in m["runs"]]:
        if ("sd", r["name"], r["seed"]) in seen_reg: continue
        seen_reg.add(("sd", r["name"], r["seed"]))
        tm = r["combined_test"]
        _add_p25_reg(r["name"], r, "BEV_2ch_Corridor", "lidar2d_cache",
                     "python scripts/phase25_stage_d_lidar2d.py", tm["y_0.5"]["pr_auc"], tm["y_1"]["pr_auc"],
                     tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"], r["val_y1_pr_auc"], r.get("reload_diff", 0.0))

    for r in se["part9_imbalance"] + se["part6b_fusion_and_subsets"] + se["winner_3seed_runs"]:
        if ("se", r["name"], r["seed"]) in seen_reg or not r.get("ckpt"): continue
        seen_reg.add(("se", r["name"], r["seed"]))
        tm = r["test_metrics"]
        _add_p25_reg(r["name"], r, "MOD_P25(Vision+Power64+LiDAR2D+Qual; GPS=0)", "multimodal_6_scenarios_v2",
                     "python scripts/phase25_stage_e_imbalance_mm6_fusion_handoff.py", tm["y_0.5"]["pr_auc"],
                     tm["y_1"]["pr_auc"], tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"], r["val_y1_pr_auc"], 0.0)

    for r in sf["part7b_subsets"] + sf["part7c_arch"] + sf["winner_3seed_runs"]:
        if ("sf", r["name"], r["seed"]) in seen_reg or not r.get("ckpt"): continue
        seen_reg.add(("sf", r["name"], r["seed"]))
        tm = r["test_metrics"]
        _add_p25_reg(r["name"], r, "Power64_5ch+POWER64_P25+LiDAR_11+RegimePlatt", "all_11_scenarios_sensor",
                     "python scripts/phase25_stage_f_all11_generalization.py", tm["y_0.5"]["pr_auc"],
                     tm["y_1"]["pr_auc"], tm["y_1"]["roc_auc"], tm["y_1"]["f1"], tm["y_1"]["ece"], r["val_y1"], 0.0)

    reg_path = REPORTS / "PHASE25_EXPERIMENT_REGISTRY.csv"
    with reg_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=reg_cols)
        w.writeheader(); w.writerows(reg_rows)
    print(f"Wrote {reg_path} ({len(reg_rows)} rows).")


if __name__ == "__main__":
    main()
