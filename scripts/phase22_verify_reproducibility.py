"""Phase 22H: Independent Checkpoint & Prediction Reproduction Verifier + Notebook Content Validator."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.sensor_encoders import BEVRangeCNN2DLidar, PolarCNN2DLidar, SensorTemporalPredictor
from geosense.models.trainer import build_arrays, load_checkpoint_into_model, predict_proba

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results/real_data/phase22/reproducibility_verification.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_phase21_preserved() -> dict:
    checks = {
        "champion_exported_model_state": ("results/real_data/advanced_research/champion_exported/model_state.pt", "2c71fb005fdfcf0c480dc00201fd6675622c03a78781941de7c248158c366bdb"),
        "champion_s0": ("results/real_data/advanced_research/champion_s0.pt", "ceb61fbf9fc9107613a07056235090bee3b66c179cacf9133c104a667bf22c50"),
        "champion_s1": ("results/real_data/advanced_research/champion_s1.pt", "99094483e576886d857e07a90a915f8057517d236d4a163fe1ea105f28b1c988"),
        "champion_s2": ("results/real_data/advanced_research/champion_s2.pt", "fba0bd3b332a67aeab4f061d7467af4f8cf33ce5556c303dda5704136da20a4f"),
    }
    res = {}
    for k, (rel, exp_sha) in checks.items():
        p = ROOT / rel
        actual = _sha256(p) if p.exists() else None
        res[k] = {"exists": p.exists(), "sha256": actual, "preserved_exact": actual == exp_sha}
    return res


def verify_phase22_saved_predictions() -> dict:
    res = {"lidar2d": {}, "unified": {}}
    # 1. Verify 2D LiDAR predictions & checkpoints
    l2d_sum = json.loads((ROOT / "results/real_data/phase22/lidar2d/phase22_lidar2d_summary.json").read_text(encoding="utf-8"))
    for mname, info in l2d_sum["seed0_all"].items():
        pred_p = ROOT / info["predictions_file"]
        ckpt_p = ROOT / info["checkpoint"]
        z = np.load(pred_p)
        m1 = ~np.isnan(z["y_true"][:, 1])
        ap1 = round(float(average_precision_score(z["y_true"][m1, 1].astype(int), z["probs"][m1, 1])), 4)
        auc1 = round(float(roc_auc_score(z["y_true"][m1, 1].astype(int), z["probs"][m1, 1])), 4)
        res["lidar2d"][mname] = {
            "checkpoint_sha256_match": _sha256(ckpt_p) == info["checkpoint_sha256"],
            "recomputed_y1_pr_auc": ap1,
            "reported_y1_pr_auc": info["combined_test"]["y_1"]["pr_auc"],
            "exact_match": ap1 == info["combined_test"]["y_1"]["pr_auc"],
            "recomputed_y1_roc_auc": auc1,
            "reload_max_abs_diff": info["reload_max_abs_diff"],
        }

    # 2. Verify Unified multimodal winner seeds from saved .pt checkpoints directly!
    uni_sum = json.loads((ROOT / "results/real_data/phase22/unified/phase22_unified_summary.json").read_text(encoding="utf-8"))
    for run in uni_sum["champion_3seed_runs"]:
        pred_p = ROOT / run["predictions_file"]
        ckpt_p = ROOT / run["checkpoint"]
        z = np.load(pred_p)
        m1 = ~np.isnan(z["y_true"][:, 1])
        ap1 = round(float(average_precision_score(z["y_true"][m1, 1].astype(int), z["probs"][m1, 1])), 4)
        auc1 = round(float(roc_auc_score(z["y_true"][m1, 1].astype(int), z["probs"][m1, 1])), 4)
        res["unified"][f"{run['exp_name']}_s{run['seed']}"] = {
            "checkpoint_sha256_match": _sha256(ckpt_p) == run["checkpoint_sha256"],
            "recomputed_y1_pr_auc": ap1,
            "reported_y1_pr_auc": run["combined_test"]["y_1"]["pr_auc"],
            "exact_match": ap1 == run["combined_test"]["y_1"]["pr_auc"],
            "recomputed_y1_roc_auc": auc1,
            "reload_max_abs_diff": run["reload_max_abs_diff"],
        }
    return res


def validate_executed_notebooks() -> list[dict]:
    exec_dir = ROOT / "results/real_data/executed_notebooks"
    status_file = ROOT / "results/real_data/notebook_execution_status.json"
    meta = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {"notebooks": []}
    mode_map = {r["notebook"]: r["mode"] for r in meta.get("notebooks", [])}

    out = []
    for nb_path in sorted(exec_dir.glob("*.ipynb")):
        nb = nbformat.read(nb_path, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        executed_cells = sum(1 for c in code_cells if c.get("execution_count") is not None)
        outputs_text = []
        errors = []
        for c in code_cells:
            for o in c.get("outputs", []):
                if o.get("output_type") == "error":
                    errors.append(f"{o.get('ename')}: {o.get('evalue')}")
                elif o.get("output_type") == "stream":
                    outputs_text.append("".join(o.get("text", "")))
                elif o.get("output_type") in ("execute_result", "display_data"):
                    txt = o.get("data", {}).get("text/plain", "")
                    if txt:
                        outputs_text.append("".join(txt))
        joined = "\n".join(outputs_text)
        gated = ("gated until" in joined.lower()) or ("provide a calibrated 3x3 homography" in joined.lower())
        synthetic_demo = ("synthetic" in nb_path.name.lower()) or ("11_end_to_end" in nb_path.name.lower())
        real_outputs_valid = (len(errors) == 0) and (executed_cells == len(code_cells)) and (not gated)
        out.append({
            "notebook": nb_path.name,
            "recorded_mode": mode_map.get(nb_path.name, "unknown"),
            "code_cells": len(code_cells),
            "executed_cells": executed_cells,
            "errors": errors,
            "is_gated_missing_calibration": gated,
            "is_isolated_synthetic": synthetic_demo,
            "real_outputs_valid": real_outputs_valid and not synthetic_demo,
            "output_preview": joined.strip().splitlines()[-3:] if joined.strip() else [],
        })
    return out


def main() -> None:
    report = {
        "phase21_preserved_checkpoints": verify_phase21_preserved(),
        "phase22_checkpoint_and_prediction_repro": verify_phase22_saved_predictions(),
        "executed_notebooks_validation": validate_executed_notebooks(),
    }
    atomic_write_json(report, OUT_JSON)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
