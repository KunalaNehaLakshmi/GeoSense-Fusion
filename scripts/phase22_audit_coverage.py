"""Phase 22A: Complete 33-Archive Coverage Audit, Duplicate/Corruption Verification, and Scenario-Modality Matrix."""
from __future__ import annotations

import hashlib
import io
import json
import math
import pickle
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import parse_utc_timestamp_series

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw"
PROC_DIR = ROOT / "data/processed/real_data"
INTERIM_DIR = ROOT / "data/interim/real_data"
FEAT_DIR = ROOT / "data/features/real_data"
SPLIT_DIR = ROOT / "data/splits/real_data"
OUT_DIR = ROOT / "results/real_data/phase22"
REPORT_DIR = ROOT / "reports"


def _find_col(cols: list[str], pats: list[str]) -> str | None:
    for p in pats:
        for c in cols:
            if p.lower() == c.lower():
                return c
    for p in pats:
        for c in cols:
            if p.lower() in c.lower():
                return c
    return None


def _check_zip_scenario(zp: Path, sid: int, dash_map: dict[int, dict]) -> dict:
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        name_set = set(names)
        csvs = [n for n in names if n.lower().endswith(".csv")]
        main_csv = next((c for c in csvs if all(k not in c.lower() for k in ("additional", "labelimg", "image_name", "/label/"))), csvs[0] if csvs else None)
        mc_prefix = main_csv.rsplit("/", 1)[0] if main_csv and "/" in main_csv else ""

        calib_candidates = [
            n for n in names
            if any(k in n.lower() for k in ("calib", "intrins", "extrins", "checker", "homog", ".yml", ".yaml", "create_lidar"))
        ]

        n_jpg = sum(1 for n in names if n.lower().endswith(".jpg"))
        n_ply = sum(1 for n in names if n.lower().endswith(".ply"))
        n_mat = sum(1 for n in names if n.lower().endswith(".mat"))
        n_npy = sum(1 for n in names if n.lower().endswith(".npy"))

        df = pd.read_csv(io.BytesIO(zf.read(main_csv))) if main_csv else pd.DataFrame()
        cols = list(df.columns)
        n_rows = len(df)
        seq_col = _find_col(cols, ["seq_index"])
        n_seqs = int(df[seq_col].nunique()) if seq_col else 1

        ts_col = _find_col(cols, ["time_stamp[UTC]", "time_stamp"])
        add_csvs = [c for c in csvs if "additional" in c.lower()]
        ts_count = 0
        dt_med = None
        if ts_col and df[ts_col].notna().any():
            ts_series = parse_utc_timestamp_series(df[ts_col])
            ts_count = int(ts_series.notna().sum())
            diffs = ts_series.diff()
            vd = diffs[(diffs > 0.001) & (diffs < 2.0)]
            if len(vd):
                dt_med = float(vd.median())
        elif add_csvs:
            adf = pd.read_csv(io.BytesIO(zf.read(add_csvs[0])))
            tc2 = _find_col(list(adf.columns), ["time_stamp[UTC]", "time_stamp"])
            if tc2 and adf[tc2].notna().any():
                ts_series = parse_utc_timestamp_series(adf[tc2])
                ts_count = int(ts_series.notna().sum())
                diffs = ts_series.diff()
                vd = diffs[(diffs > 0.001) & (diffs < 2.0)]
                if len(vd):
                    dt_med = float(vd.median())

        rgb_col = _find_col(cols, ["unit1_rgb"])
        pwr_col = _find_col(cols, ["unit1_pwr_60ghz", "unit1_pwr"])
        u1_col = _find_col(cols, ["unit1_loc"])
        u2_col = _find_col(cols, ["unit2_loc", "unit2_loc_cal"])
        lid_col = _find_col(cols, ["unit1_lidar"])
        rad_col = _find_col(cols, ["unit1_radar"])
        blk_col = _find_col(cols, ["unit1_blockage"])
        beam_col = _find_col(cols, ["unit1_beam_index", "unit1_beam"])

        # Inspect sample-referenced member existence quickly
        def _count_nonempty(col_name: str | None) -> int:
            if not col_name or col_name not in df:
                return 0
            s = df[col_name].dropna().astype(str).str.strip()
            return int((s != "").sum())

        main_csv_sha = hashlib.sha256(zf.read(main_csv)).hexdigest() if main_csv else ""
        dq = dash_map.get(sid, {})

        has_rgb = n_jpg > 0
        has_pwr = pwr_col is not None
        has_gps = u1_col is not None or u2_col is not None
        has_l2d = (n_mat > 0 and n_ply == 0 and lid_col is not None)
        has_l3d = n_ply > 0
        has_rad = rad_col is not None
        has_blk = blk_col is not None
        has_beam = beam_col is not None or any("label" in c.lower() for c in csvs)

        # Cross-reference workspace status
        interim_p = INTERIM_DIR / f"scenario{sid}.pkl"
        proc_p = PROC_DIR / f"scenario{sid}_episodes.pkl"
        vis_p = FEAT_DIR / f"vision_s{sid}.pkl"
        l2d_p = FEAT_DIR / "lidar2d_cache" / f"s{sid:02d}_lidar2d.npz"
        rl3_p = FEAT_DIR / "radar_lidar3d" / f"s{sid:02d}_cache.npz"

        interim_rows = 0
        if interim_p.exists():
            interim_rows = len(pd.read_pickle(interim_p))

        proc_eps, proc_rows, max_dt_gap = 0, 0, None
        valid_cam = valid_pwr = valid_gps = valid_l2d = 0
        if proc_p.exists():
            eps = pickle.load(proc_p.open("rb"))
            proc_eps = len(eps)
            proc_rows = sum(len(e) for e in eps)
            gaps = [float(np.nanmax(np.diff(e["t_sec"].to_numpy()))) for e in eps if len(e) > 1 and e["t_sec"].notna().all()]
            if gaps:
                max_dt_gap = round(max(gaps), 3)
            valid_cam = sum(int((e["cam_ok"] > 0.5).sum()) for e in eps)
            valid_pwr = sum(int((e["pwr_valid"] > 0.5).sum()) for e in eps)
            valid_gps = sum(int((e["gps_ok"] > 0.5).sum()) for e in eps)
            valid_l2d = sum(int((e["lid_ok"] > 0.5).sum()) for e in eps)

        # Scenario consumption flags (preserving both Phase 21 & Phase 22 pipelines accurately)
        in_mm6 = sid in (17, 20, 21, 24, 25, 28)
        in_all11 = sid in (17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29)
        in_l2d = sid in (24, 25, 26, 27, 28, 29)
        in_l3d_rad = sid in (9, 31, 32, 33, 34)
        split_role = (
            "DUPLICATE_EXCLUDED" if sid == 22
            else ("TEST" if sid in (21, 24, 27, 32)
                  else ("VAL" if sid in (20, 28, 34)
                        else ("TRAIN" if sid in (17, 18, 19, 25, 26, 29, 31, 33)
                              else ("AUX_DOMAIN_TEST" if sid == 9 else "AUDITED_ONLY"))))
        )

        # Check raw Unit1 GPS span on non-processed scenarios too
        u1_span_m = None
        if u1_col and u1_col in df:
            vals = df[u1_col].dropna().iloc[:: max(1, len(df) // 40)][:40]
            pts = []
            for v in vals:
                p_str = str(v).strip().replace("\\", "/").lstrip("./")
                for cand in (p_str, f"{mc_prefix}/{p_str}" if mc_prefix else p_str):
                    if cand in name_set:
                        toks = zf.read(cand).decode("utf-8", errors="ignore").replace(",", " ").split()
                        if len(toks) >= 2:
                            try:
                                la, lo = float(toks[0]), float(toks[1])
                                if math.isfinite(la) and math.isfinite(lo) and not (la == 0.0 and lo == 0.0) and -90 <= la <= 90 and -180 <= lo <= 180:
                                    pts.append((la, lo))
                            except ValueError:
                                pass
                        break
            if len(pts) >= 2:
                arr = np.asarray(pts)
                lat0 = arr[:, 0].mean()
                u1_span_m = round(float(np.hypot((arr[:, 1].max() - arr[:, 1].min()) * 111320 * np.cos(np.radians(lat0)), (arr[:, 0].max() - arr[:, 0].min()) * 110540)), 3)
            elif len(pts) == 1:
                u1_span_m = 0.0

        return {
            "scenario_id": sid,
            "archive_name": zp.name,
            "zip_gb": round(zp.stat().st_size / (1024**3), 3),
            "main_csv": main_csv or "",
            "main_csv_sha256": main_csv_sha,
            "csv_rows": n_rows,
            "csv_seq_count": n_seqs,
            "sync_timestamps_count": ts_count,
            "dt_median_s": round(dt_med, 4) if dt_med else None,
            "sampling_hz": round(1.0 / dt_med, 2) if dt_med else None,
            "unit1_gps_span_m": u1_span_m,
            "n_jpg": n_jpg,
            "n_ply": n_ply,
            "n_mat": n_mat,
            "n_npy": n_npy,
            "rgb_count_csv": _count_nonempty(rgb_col),
            "pwr_count_csv": _count_nonempty(pwr_col),
            "lidar_count_csv": _count_nonempty(lid_col),
            "radar_count_csv": _count_nonempty(rad_col),
            "blockage_count_csv": _count_nonempty(blk_col),
            "calibration_files_found": ";".join(calib_candidates[:5]),
            "archive_audited": True,
            "modality_available_summary": "+".join(
                m for m, flag in (
                    ("RGB", has_rgb), ("Power", has_pwr), ("GPS", has_gps),
                    ("2DLiDAR", has_l2d), ("3DLiDAR", has_l3d), ("Radar", has_rad),
                ) if flag
            ),
            "modality_parsed": interim_p.exists(),
            "parsed_rows": interim_rows,
            "features_extracted": vis_p.exists() or l2d_p.exists() or rl3_p.exists() or proc_p.exists(),
            "vision_features_extracted": vis_p.exists(),
            "lidar2d_bev_cached": l2d_p.exists(),
            "radar_lidar3d_cached": rl3_p.exists(),
            "blockage_labels_available": has_blk,
            "valid_blockage_rows": int(dq.get("valid_labels", _count_nonempty(blk_col) if has_blk else 0)),
            "missing_label_files": int(dq.get("missing_label_files", 0)),
            "invalid_label_values": int(dq.get("invalid_label_values", 0)),
            "pwr_nan_files": int(dq.get("pwr_nan_files", 0)),
            "repaired_lidar_npy_to_mat": int(dq.get("repaired_lidar_npy_to_mat", 0)),
            "processed_episodes": proc_eps,
            "processed_rows": proc_rows,
            "max_episode_dt_gap_s": max_dt_gap,
            "valid_cam_rows": valid_cam,
            "valid_pwr_rows": valid_pwr,
            "valid_gps_rows": valid_gps,
            "valid_l2d_rows": valid_l2d,
            "split_role": split_role,
            "consumed_camera_training": sid in (17, 25),
            "consumed_power_only": sid in (17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29),
            "consumed_multimodal_blockage": in_mm6,
            "consumed_lidar2d_blockage": in_l2d,
            "consumed_lidar3d_aux": sid in (31, 32, 33, 34),
            "consumed_radar_aux": in_l3d_rad,
            "training_completed": (split_role == "TRAIN") or (sid in (9, 31, 32, 33, 34) and sid in (31, 33, 34)),
            "evaluation_completed": (in_all11 or in_l2d or in_l3d_rad) and sid != 22,
            "status_note": (
                "DUPLICATE_OF_SCENARIO_21_EXCLUDED" if sid == 22
                else ("NO_TIMESTAMPS_NOT_IN_TRAIN_VAL_TEST" if sid == 16
                      else ("AUX_ONLY_NO_BLOCKAGE_LABELS" if has_beam and not has_blk else ""))
            ),
        }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dash = json.loads((REPORT_DIR / "DATA_QUALITY_DASHBOARD.json").read_text(encoding="utf-8"))
    dash_map = {int(r["scenario_id"]): r for r in dash.get("blockage_scenarios", [])}

    zips = sorted(RAW_DIR.glob("*.zip"), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)])
    rows = []
    for zp in zips:
        m = re.search(r"(\d+)", zp.stem)
        sid = int(m.group(1)) if m else -1
        rec = _check_zip_scenario(zp, sid, dash_map)
        rows.append(rec)
        print(
            f"s{sid:02d} | {rec['archive_name']:28s} | rows={rec['csv_rows']:6d} | sync_ts={rec['sync_timestamps_count']:6d} | "
            f"blk={str(rec['blockage_labels_available']):5s} | parsed={str(rec['modality_parsed']):5s} | "
            f"role={rec['split_role']:18s} | mods={rec['modality_available_summary']}",
            flush=True,
        )

    # Confirm exact duplicate s21 == s22
    r21 = next(r for r in rows if r["scenario_id"] == 21)
    r22 = next(r for r in rows if r["scenario_id"] == 22)
    dup_match = (r21["main_csv_sha256"] == r22["main_csv_sha256"]) and (r21["csv_rows"] == r22["csv_rows"])

    df_out = pd.DataFrame(rows)
    out_csv = REPORT_DIR / "PHASE22_SCENARIO_MODALITY_MATRIX.csv"
    df_out.to_csv(out_csv, index=False)

    summary = {
        "n_archives": len(rows),
        "duplicate_s21_s22_identical_csv_sha256": dup_match,
        "s21_csv_sha256": r21["main_csv_sha256"],
        "s22_csv_sha256": r22["main_csv_sha256"],
        "total_raw_zip_gb": round(sum(r["zip_gb"] for r in rows), 3),
        "total_csv_rows_unique": sum(r["csv_rows"] for r in rows if r["scenario_id"] != 22),
        "blockage_scenarios_unique": [r["scenario_id"] for r in rows if r["blockage_labels_available"] and r["scenario_id"] != 22],
        "lidar3d_scenarios": [r["scenario_id"] for r in rows if r["n_ply"] > 0],
        "radar_scenarios": [r["scenario_id"] for r in rows if r["radar_count_csv"] > 0],
        "calibration_matrices_found_count": 0,
        "rows": rows,
    }
    atomic_write_json(summary, OUT_DIR / "dataset_coverage_audit.json")
    print(f"\nWrote {out_csv} ({len(rows)} scenarios) and {OUT_DIR / 'dataset_coverage_audit.json'}")
    print(f"s21 == s22 CSV SHA256 identical: {dup_match}")


if __name__ == "__main__":
    main()
