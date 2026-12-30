"""Phase 1 Master Re-Audit: inspect all 33 ZIPs in data/raw/ and inventory codebase capabilities."""
from __future__ import annotations
import csv, io, json, math, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.data.real_dataset import parse_utc_timestamp_series

RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _find_col(cols, patterns):
    for p in patterns:
        for c in cols:
            if p.lower() == c.lower():
                return c
    for p in patterns:
        for c in cols:
            if p.lower() in c.lower():
                return c
    return None


def _read_member_text(zf: zipfile.ZipFile, name_set: set[str], mc_prefix: str, val: str) -> str | None:
    if not isinstance(val, str) or not val.strip() or val.strip().lower() == "nan":
        return None
    p = val.strip().replace("\\", "/").lstrip("./")
    cands = [p]
    if mc_prefix:
        cands.append(f"{mc_prefix}/{p}")
    for c in cands:
        if c in name_set:
            return zf.read(c).decode("utf-8", errors="ignore")
    return None


def _parse_latlon_span(zf, name_set, mc_prefix, series):
    pts = []
    if series is None:
        return None
    vals = series.dropna().iloc[::max(1, len(series) // 80)][:80]
    for v in vals:
        txt = _read_member_text(zf, name_set, mc_prefix, str(v))
        if not txt:
            continue
        toks = txt.replace(",", " ").split()
        if len(toks) >= 2:
            try:
                lat, lon = float(toks[0]), float(toks[1])
                if math.isfinite(lat) and math.isfinite(lon) and not (lat == 0.0 and lon == 0.0) and -90 <= lat <= 90 and -180 <= lon <= 180:
                    pts.append((lat, lon))
            except ValueError:
                pass
    if len(pts) < 2:
        return 0.0 if len(pts) == 1 else None
    arr = np.asarray(pts, float)
    lat0 = float(arr[:, 0].mean())
    dx = (arr[:, 1].max() - arr[:, 1].min()) * 111320.0 * math.cos(math.radians(lat0))
    dy = (arr[:, 0].max() - arr[:, 0].min()) * 110540.0
    return float(math.hypot(dx, dy))


def main():
    zips = sorted(RAW_DIR.glob("*.zip"), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)])
    rows = []
    extra_notes = {}

    for zp in zips:
        m = re.search(r"(\d+)", zp.stem)
        sid = int(m.group(1)) if m else -1
        with zipfile.ZipFile(zp) as zf:
            names = zf.namelist()
            name_set = set(names)
            csvs = [n for n in names if n.lower().endswith(".csv")]
            # Prefer scenarioX*.csv over additional/labelimg helper csvs
            main_csv = None
            for c in csvs:
                cl = c.lower()
                if "additional" not in cl and "labelimg" not in cl and "image_name" not in cl and "/label/" not in cl:
                    main_csv = c
                    break
            if main_csv is None and csvs:
                main_csv = csvs[0]

            mc_prefix = main_csv.rsplit("/", 1)[0] if main_csv and "/" in main_csv else ""
            calib_hits = [
                n for n in names
                if any(k in n.lower() for k in ["calib", "intrins", "extrins", "homog", "imu", ".yml", ".yaml", "create_lidar"])
            ]

            cols = []
            n_rows = 0
            n_seqs = 0
            dt_med = None
            fps_hz = None
            ts_avail = False
            u1_span_m = None
            u2_span_m = None
            has_blockage = False
            has_beam = False
            has_bbox = False
            has_rgb = any(n.lower().endswith(".jpg") for n in names)
            has_pwr = False
            has_gps = False
            has_lidar_2d = False
            has_lidar_3d = any(n.lower().endswith(".ply") for n in names)
            has_radar = False
            radar_fmt = ""
            lidar_fmt = "3D_PLY" if has_lidar_3d else ""
            pos_count = None
            neg_invalid_count = None

            if main_csv:
                df = pd.read_csv(io.BytesIO(zf.read(main_csv)))
                cols = list(df.columns)
                n_rows = len(df)
                seq_col = _find_col(cols, ["seq_index"])
                n_seqs = int(df[seq_col].nunique()) if seq_col else 1
                ts_col = _find_col(cols, ["time_stamp[UTC]", "time_stamp"])
                if ts_col and df[ts_col].notna().any():
                    t_sec = parse_utc_timestamp_series(df[ts_col].head(min(len(df), 5000)))
                    diffs = t_sec.diff()
                    valid_d = diffs[(diffs > 0.001) & (diffs < 2.0)]
                    if len(valid_d) > 0:
                        ts_avail = True
                        dt_med = float(valid_d.median())
                        fps_hz = float(1.0 / dt_med)

                has_pwr = _find_col(cols, ["unit1_pwr_60ghz", "unit1_pwr"]) is not None
                u1_col = _find_col(cols, ["unit1_loc"])
                u2_col = _find_col(cols, ["unit2_loc", "unit2_loc_cal"])
                has_gps = u1_col is not None or u2_col is not None
                if u1_col:
                    u1_span_m = _parse_latlon_span(zf, name_set, mc_prefix, df[u1_col])
                if u2_col:
                    u2_span_m = _parse_latlon_span(zf, name_set, mc_prefix, df[u2_col])

                blk_col = _find_col(cols, ["unit1_blockage"])
                has_blockage = blk_col is not None
                beam_col = _find_col(cols, ["unit1_beam_index", "unit1_beam"])
                if not beam_col:
                    # Check Scenario3/4 helper label CSVs
                    lbl_csvs = [c for c in csvs if "label" in c.lower()]
                    for lc in lbl_csvs:
                        ldf = pd.read_csv(io.BytesIO(zf.read(lc)), nrows=5)
                        if _find_col(list(ldf.columns), ["unit1_beam_index", "unit1_beam"]):
                            beam_col = lc
                            break
                has_beam = beam_col is not None
                has_bbox = _find_col(cols, ["unit1_bbox"]) is not None or any("bbox" in n.lower() for n in names)

                lid_col = _find_col(cols, ["unit1_lidar"])
                if lid_col and not has_lidar_3d:
                    sample_l = str(df[lid_col].dropna().iloc[0]) if df[lid_col].notna().any() else ""
                    if ".mat" in sample_l.lower() or any("lidar" in n.lower() and n.lower().endswith(".mat") for n in names):
                        has_lidar_2d = True
                        lidar_fmt = "2D_MAT"

                rad_col = _find_col(cols, ["unit1_radar"])
                if rad_col:
                    has_radar = True
                    sample_r = str(df[rad_col].dropna().iloc[0]) if df[rad_col].notna().any() else ""
                    if ".npy" in sample_r.lower():
                        radar_fmt = "4ANT_NPY"
                    elif ".mat" in sample_r.lower():
                        radar_fmt = "4ANT_MAT"

                # Inspect Scenarios 2/3/4/5 timestamps & GPS inside additional CSV if ts missing
                add_csvs = [c for c in csvs if "additional" in c.lower()]
                if not ts_avail and add_csvs:
                    adf = pd.read_csv(io.BytesIO(zf.read(add_csvs[0])))
                    tc2 = _find_col(list(adf.columns), ["time_stamp[UTC]", "time_stamp"])
                    if tc2:
                        t2 = parse_utc_timestamp_series(adf[tc2].head(2000))
                        vd = t2.diff()
                        vd = vd[(vd > 0.001) & (vd < 2.0)]
                        if len(vd) > 0:
                            ts_avail = True
                            dt_med = float(vd.median())
                            fps_hz = float(1.0 / dt_med)

                # Inspect first label values quickly if blockage scenario
                if has_blockage and blk_col and sid == 27:
                    pass

            is_dup_22 = (sid == 22)
            supervised_blk = has_blockage and not is_dup_22
            # Disjoint scenarios without blockage labels can be used for SSL/auxiliary pretraining
            # Exclude 22 (dup of 21); unlabeled s1-15, s23, s9, s31-34 are usable for SSL/aux without test leakage
            aux_pretrain = (not has_blockage) and (sid not in (22,))

            u1_motion = (
                "moving" if (u1_span_m is not None and u1_span_m > 5.0)
                else ("static" if u1_span_m is not None else "unknown_no_u1_gps")
            )
            u2_motion = (
                "moving" if (u2_span_m is not None and u2_span_m > 5.0)
                else ("static" if u2_span_m is not None else "unknown_no_u2_gps")
            )

            row = {
                "scenario_id": sid,
                "archive_name": zp.name,
                "zip_gb": round(zp.stat().st_size / (1024**3), 3),
                "sample_count": n_rows,
                "seq_count_csv": n_seqs,
                "rgb": has_rgb,
                "mmwave_power": has_pwr,
                "gps": has_gps,
                "lidar_2d": has_lidar_2d,
                "lidar_3d": has_lidar_3d,
                "lidar_format": lidar_fmt,
                "radar": has_radar,
                "radar_format": radar_fmt,
                "bbox_or_drone": has_bbox or (sid == 23),
                "blockage_label": has_blockage,
                "beam_label": has_beam,
                "timestamp_available": ts_avail,
                "dt_median_s": round(dt_med, 4) if dt_med is not None else None,
                "sampling_hz": round(fps_hz, 2) if fps_hz is not None else None,
                "unit1_gps_span_m": round(u1_span_m, 2) if u1_span_m is not None else None,
                "unit1_platform": u1_motion,
                "unit2_gps_span_m": round(u2_span_m, 2) if u2_span_m is not None else None,
                "unit2_platform": u2_motion,
                "calibration_files_found": ";".join(calib_hits[:5]),
                "supervised_blockage_usable": supervised_blk,
                "auxiliary_or_ssl_usable": aux_pretrain,
                "notes": "DUPLICATE_OF_SCENARIO_21" if is_dup_22 else "",
            }
            rows.append(row)
            print(
                f"s{sid:02d} | N={n_rows:6d} | blk={str(has_blockage):5s} | "
                f"ts={str(ts_avail):5s} ({row['sampling_hz']} Hz) | "
                f"u1={u1_motion}({row['unit1_gps_span_m']}) u2={u2_motion}({row['unit2_gps_span_m']}) | "
                f"L2D={has_lidar_2d} L3D={has_lidar_3d} RAD={has_radar} | calib={len(calib_hits)}",
                flush=True,
            )

    out_csv = REPORT_DIR / "MODALITY_COVERAGE_MATRIX.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(rows)} scenarios)")


if __name__ == "__main__":
    main()
