"""Phase 4: Parse, validate, and index all unique real DeepSense6G blockage scenarios (16-21, 24-29).

Reads from extracted directories (data/extracted/scenarioXX) when present, or streams directly
from raw ZIPs (data/raw/scenarioXX.zip). Produces:
  - data/interim/real_data/scenarioXX.pkl  (validated per-scenario DataFrame with power/GPS/LiDAR summary + labels + episode_id)
  - reports/sample_index.csv               (sample-level index across all scenarios)
  - reports/dataset_validation_report.md   (comprehensive validation statistics)
"""
from __future__ import annotations
import io, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import (
    BLOCKAGE_SCENARIOS,
    DUPLICATE_SCENARIOS,
    assign_contiguous_episodes,
    discover_source,
    parse_blockage_value,
    parse_gps_text,
    parse_power_text,
    summarize_2d_lidar,
    summarize_power_vector,
)
from geosense.data.scenario_adapter import latlon_to_local


INTERIM_DIR = Path("data/interim/real_data")
REPORTS_DIR = Path("reports")


def process_one_scenario(scenario_id: int, force: bool = False) -> tuple[pd.DataFrame, dict]:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    pkl_path = INTERIM_DIR / f"scenario{scenario_id}.pkl"
    stats_path = INTERIM_DIR / f"scenario{scenario_id}_stats.json"
    if pkl_path.exists() and stats_path.exists() and not force:
        return pd.read_pickle(pkl_path), json.loads(stats_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    with discover_source(scenario_id) as src:
        raw_df = src.read_csv()
        raw_df = assign_contiguous_episodes(raw_df, scenario_id)
        n = len(raw_df)
        dup_ids = int(raw_df["index"].duplicated().sum()) if "index" in raw_df.columns else 0

        # Timestamp monotonicity & gap count per episode
        ts_inconsistencies = 0
        if raw_df["has_timestamp"].iloc[0]:
            for _, grp in raw_df.groupby("episode_num", sort=False):
                diffs = grp["t_sec"].diff().dropna()
                ts_inconsistencies += int((diffs < -1e-6).sum() or (diffs == 0).sum())

        has_gps = "unit1_loc" in raw_df.columns and "unit2_loc" in raw_df.columns
        has_lidar = "unit1_lidar" in raw_df.columns
        has_lidar_scr = "unit1_lidar_SCR" in raw_df.columns

        # Cache identical static files (e.g. unit1_loc is often one file for the whole scenario)
        txt_cache: dict[str, str] = {}

        def cached_text(key: str) -> str:
            if len(txt_cache) > 5000:
                txt_cache.clear()
            if key not in txt_cache:
                txt_cache[key] = src.read_text(key)
            return txt_cache[key]

        rows = []
        missing_rgb = 0
        missing_pwr = 0
        missing_lbl = 0
        missing_gps = 0
        missing_lid = 0
        repaired_lid = 0
        pwr_nan_files = 0
        lbl_invalid = 0

        for i in range(n):
            row = raw_df.iloc[i]
            rgb_key, _ = src.resolve_member(row.get("unit1_rgb"))
            pwr_key, _ = src.resolve_member(row.get("unit1_pwr_60ghz"))
            lbl_key, _ = src.resolve_member(row.get("unit1_blockage"))

            if rgb_key is None:
                missing_rgb += 1
            if pwr_key is None:
                missing_pwr += 1
            if lbl_key is None:
                missing_lbl += 1

            # Label
            if lbl_key is not None:
                blocked, lbl_code = parse_blockage_value(src.read_text(lbl_key))
                if np.isnan(blocked):
                    lbl_invalid += 1
            else:
                blocked, lbl_code = float("nan"), float("nan")

            # Power
            if pwr_key is not None:
                pwr_arr, n_nan = parse_power_text(src.read_text(pwr_key))
                if n_nan > 0:
                    pwr_nan_files += 1
                pwr_feats = summarize_power_vector(pwr_arr)
            else:
                pwr_feats = summarize_power_vector(np.empty((0,), dtype=np.float32))

            # GPS
            gps_ok = 0.0
            ue_x_m, ue_y_m, gps_dist_m = 0.0, 0.0, 0.0
            u1_lat, u1_lon, u2_lat, u2_lon = float("nan"), float("nan"), float("nan"), float("nan")
            if has_gps:
                u1_key, _ = src.resolve_member(row.get("unit1_loc"))
                u2_key, _ = src.resolve_member(row.get("unit2_loc"))
                if u1_key and u2_key:
                    lat1, lon1, ok1 = parse_gps_text(cached_text(u1_key))
                    lat2, lon2, ok2 = parse_gps_text(cached_text(u2_key))
                    if ok1 and ok2:
                        u1_lat, u1_lon, u2_lat, u2_lon = lat1, lon1, lat2, lon2
                        lx, ly = latlon_to_local(lat2, lon2, lat1, lon1, heading_deg=0.0)
                        ue_x_m, ue_y_m = float(lx), float(ly)
                        gps_dist_m = float(np.hypot(ue_x_m, ue_y_m))
                        gps_ok = 1.0
                    else:
                        missing_gps += 1
                else:
                    missing_gps += 1

            # 2D LiDAR (.mat)
            lid_feats = summarize_2d_lidar(None, None)
            lid_key = None
            if has_lidar:
                lid_key, rep = src.resolve_member(row.get("unit1_lidar"), repair_npy_to_mat=True)
                if rep:
                    repaired_lid += 1
                scr_key, _ = src.resolve_member(row.get("unit1_lidar_SCR"), repair_npy_to_mat=True) if has_lidar_scr else (None, False)
                if lid_key is None:
                    missing_lid += 1
                else:
                    try:
                        raw_mat = loadmat(io.BytesIO(src.read_bytes(lid_key))).get("data")
                        scr_mat = loadmat(io.BytesIO(src.read_bytes(scr_key))).get("data") if scr_key else None
                        lid_feats = summarize_2d_lidar(raw_mat, scr_mat)
                    except Exception:
                        missing_lid += 1

            valid_label = not np.isnan(blocked)
            valid_row = bool(valid_label and rgb_key is not None and pwr_feats["pwr_valid"] > 0.5)

            rows.append({
                "scenario_id": scenario_id,
                "sample_index": int(row["index"]) if "index" in row and pd.notna(row["index"]) else i + 1,
                "seq_index": int(row["seq_index"]) if "seq_index" in row and pd.notna(row["seq_index"]) else 1,
                "episode_num": int(row["episode_num"]),
                "episode_id": row["episode_id"],
                "t_sec": float(row["t_sec"]) if pd.notna(row["t_sec"]) else float("nan"),
                "has_timestamp": bool(row["has_timestamp"]),
                "rgb_path": rgb_key or "",
                "rgb_ok": float(rgb_key is not None),
                "pwr_path": pwr_key or "",
                "lbl_path": lbl_key or "",
                "lid_path": lid_key or "",
                "blocked": blocked,
                "label_code": lbl_code,
                "valid_label": valid_label,
                "valid_row": valid_row,
                **pwr_feats,
                "gps_ok": gps_ok,
                "u1_lat": u1_lat,
                "u1_lon": u1_lon,
                "u2_lat": u2_lat,
                "u2_lon": u2_lon,
                "gps_dx_m": ue_x_m,
                "gps_dy_m": ue_y_m,
                "gps_dist_m": gps_dist_m,
                **lid_feats,
            })

    df_out = pd.DataFrame(rows)
    elapsed = time.perf_counter() - t0
    stats = {
        "scenario_id": scenario_id,
        "source_mode": src.mode,
        "total_rows": int(n),
        "valid_rows": int(df_out["valid_row"].sum()),
        "invalid_rows": int((~df_out["valid_row"]).sum()),
        "valid_labels": int(df_out["valid_label"].sum()),
        "blocked_1": int((df_out["blocked"] == 1.0).sum()),
        "unblocked_0": int((df_out["blocked"] == 0.0).sum()),
        "missing_label_files": missing_lbl,
        "invalid_label_values": lbl_invalid,
        "missing_rgb_files": missing_rgb,
        "missing_pwr_files": missing_pwr,
        "pwr_nan_files": pwr_nan_files,
        "missing_or_invalid_gps": missing_gps,
        "missing_lidar_files": missing_lid,
        "repaired_lidar_npy_to_mat": repaired_lid,
        "duplicate_sample_ids": dup_ids,
        "timestamp_inconsistencies": ts_inconsistencies,
        "n_episodes": int(df_out["episode_id"].nunique()),
        "has_gps": bool(has_gps),
        "has_lidar_2d": bool(has_lidar),
        "elapsed_seconds": round(elapsed, 2),
    }
    df_out.to_pickle(pkl_path)
    atomic_write_json(stats, stats_path)
    print(
        f"s{scenario_id:02d} ({src.mode:9s}): total={n:6d}, valid={stats['valid_rows']:6d}, "
        f"blk={stats['blocked_1']:5d}, clr={stats['unblocked_0']:6d}, miss_lbl={missing_lbl}, "
        f"inv_lbl={lbl_invalid}, eps={stats['n_episodes']}, {elapsed:.1f}s",
        flush=True,
    )
    return df_out, stats


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_stats = []
    index_chunks = []
    for sid in BLOCKAGE_SCENARIOS:
        df, st = process_one_scenario(sid)
        all_stats.append(st)
        index_chunks.append(df[["scenario_id", "sample_index", "seq_index", "episode_id", "t_sec", "blocked", "label_code", "valid_row", "rgb_ok", "pwr_valid", "gps_ok", "lid_ok", "rgb_path"]])

    full_idx = pd.concat(index_chunks, ignore_index=True)
    full_idx.to_csv(REPORTS_DIR / "sample_index.csv", index=False)

    tot_rows = sum(s["total_rows"] for s in all_stats)
    tot_valid = sum(s["valid_rows"] for s in all_stats)
    tot_blk = sum(s["blocked_1"] for s in all_stats)
    tot_clr = sum(s["unblocked_0"] for s in all_stats)
    tot_eps = sum(s["n_episodes"] for s in all_stats)

    lines = [
        "# Phase 4: Real Dataset Validation Report",
        "",
        f"**Unique Explicit-Blockage Scenarios Validated:** `{len(BLOCKAGE_SCENARIOS)}` (`{list(BLOCKAGE_SCENARIOS)}`)",
        f"**Excluded Duplicate Scenario:** `scenario22` (duplicate of `scenario21` — excluded to prevent data leakage)",
        f"**Total Rows:** `{tot_rows:,}` | **Valid Rows:** `{tot_valid:,}` | **Invalid Rows:** `{tot_rows - tot_valid:,}`",
        f"**Label Distribution (Valid Labels):** `0 (clear) = {tot_clr:,}` (`{100*tot_clr/max(tot_clr+tot_blk,1):.2f}%`), `1 (blocked) = {tot_blk:,}` (`{100*tot_blk/max(tot_clr+tot_blk,1):.2f}%`)",
        f"**Contiguous Episodes Created:** `{tot_eps}`",
        "",
        "## Per-Scenario Validation Summary",
        "",
        "| Scenario | Source | Rows | Valid Rows | Invalid | Unblocked (0) | Blocked (1) | Missing Labels | Invalid Labels (`-1`) | Missing Power/NaN | Missing/Inv GPS | Missing LiDAR | Repaired `.npy->.mat` | Dup IDs | TS Issues | Episodes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in all_stats:
        lines.append(
            f"| s{s['scenario_id']:02d} | {s['source_mode']} | {s['total_rows']:,} | {s['valid_rows']:,} | {s['invalid_rows']:,} | "
            f"{s['unblocked_0']:,} | {s['blocked_1']:,} | {s['missing_label_files']:,} | {s['invalid_label_values']:,} | "
            f"{s['missing_pwr_files']}/{s['pwr_nan_files']} | {s['missing_or_invalid_gps']:,} | {s['missing_lidar_files']:,} | "
            f"{s['repaired_lidar_npy_to_mat']:,} | {s['duplicate_sample_ids']} | {s['timestamp_inconsistencies']} | {s['n_episodes']} |"
        )
    lines += [
        "",
        "## Modality Availability Across Validated Blockage Scenarios",
        "",
        "- **RGB Camera (`rgb_ok`)**: Present in all 12 blockage scenarios (`16–21, 24–29`).",
        "- **mmWave Power (`pwr_valid`)**: Scalar power in `s16`; 64-beam power vectors in `s17–21, s24–29`. NaN power files explicitly flagged (`pwr_valid=0`).",
        "- **GPS (`gps_ok`)**: Present in `s17–21, s24–29`; absent in `s16` (`gps_ok=0`).",
        "- **2D Polar LiDAR (`lid_ok`)**: Present in `s24–29` (`460x2` raw + `216x2` SCR `.mat` files); absent in `s16–21` (`lid_ok=0`).",
        "- **Radar & 3D LiDAR**: Not available in any explicit-blockage scenario (present only in beam-prediction scenarios `s09` and `s31–34`).",
    ]
    (REPORTS_DIR / "dataset_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved reports/sample_index.csv ({len(full_idx):,} rows) and reports/dataset_validation_report.md")


if __name__ == "__main__":
    main()
