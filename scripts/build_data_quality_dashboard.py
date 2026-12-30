"""Phase 2: Generate Data Quality Dashboard & validate auxiliary multimodal scenarios (s09, s31-34)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.adapters import (
    BlockageLabelAdapter,
    GPSAdapter,
    MetadataCalibrationAdapter,
    MmWavePowerAdapter,
)
from geosense.data.real_dataset import assign_contiguous_episodes, discover_source


INTERIM_DIR = Path("data/interim/real_data")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def index_non_blockage_multimodal(scenarios=(9, 31, 32, 33, 34), force: bool = False):
    """Index auxiliary radar/3D LiDAR scenarios with exact episode assignment, power, GPS, and beam/range targets."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    gps_ad = GPSAdapter()
    pwr_ad = MmWavePowerAdapter()
    lbl_ad = BlockageLabelAdapter()
    meta_ad = MetadataCalibrationAdapter()
    summaries = {}
    for sid in scenarios:
        out_pkl = INTERIM_DIR / f"scenario{sid}.pkl"
        stat_json = INTERIM_DIR / f"scenario{sid}_stats.json"
        if out_pkl.exists() and stat_json.exists() and not force:
            summaries[sid] = json.loads(stat_json.read_text(encoding="utf-8"))
            print(f"[cached] s{sid:02d}", flush=True)
            continue
        t0 = time.perf_counter()
        with discover_source(sid) as src:
            df_raw = src.read_csv()
            df = assign_contiguous_episodes(df_raw, sid, gap_threshold_s=2.0)
            m_info = meta_ad.summarize(df_raw, sid)
            recs = []
            for idx, row in df.iterrows():
                gps_d = gps_ad.load(src, row)
                _, pwr_d = pwr_ad.load(src, row)
                lbl_d = lbl_ad.parse(src, row)
                rgb_k, _ = src.resolve_member(row.get("unit1_rgb"), repair_npy_to_mat=False)
                lid_k, _ = src.resolve_member(row.get("unit1_lidar"), repair_npy_to_mat=False)
                rad_k, _ = src.resolve_member(row.get("unit1_radar"), repair_npy_to_mat=False)
                recs.append({
                    "scenario_id": int(sid),
                    "sample_index": int(row.get("index", idx)),
                    "episode_id": str(row["episode_id"]),
                    "t_sec": float(row["t_sec"]) if pd.notna(row["t_sec"]) else np.nan,
                    "has_timestamp": bool(row["has_timestamp"]),
                    "rgb_path": rgb_k or "",
                    "lidar_path": lid_k or "",
                    "radar_path": rad_k or "",
                    "beam_index": lbl_d["beam_index"],
                    "max_pwr_csv": lbl_d["max_pwr"],
                    "unit2_speed_kmph": float(row["unit2_spd_over_grnd_kmph"]) if "unit2_spd_over_grnd_kmph" in row.index and pd.notna(row["unit2_spd_over_grnd_kmph"]) else np.nan,
                    **gps_d,
                    **pwr_d,
                })
            out_df = pd.DataFrame(recs)
            out_df.to_pickle(out_pkl)
            summ = {
                **m_info,
                "valid_gps_rate": float(out_df["gps_ok"].mean()),
                "valid_pwr_rate": float(out_df["pwr_valid"].mean()),
                "rgb_present_rate": float((out_df["rgb_path"] != "").mean()),
                "lidar_present_rate": float((out_df["lidar_path"] != "").mean()),
                "radar_present_rate": float((out_df["radar_path"] != "").mean()),
                "mean_unit2_dist_m": float(out_df.loc[out_df["gps_ok"] > 0.5, "gps_dist_m"].mean()) if (out_df["gps_ok"] > 0.5).any() else None,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            atomic_write_json(summ, stat_json)
            summaries[sid] = summ
            print(f"[indexed] s{sid:02d} | N={len(out_df)} | ep={summ['n_episodes']} | dt={summ['dt_median_s']}s | mean_range={summ['mean_unit2_dist_m']:.1f}m ({summ['elapsed_s']}s)", flush=True)
    return summaries


def build_dashboard():
    cov = pd.read_csv("reports/MODALITY_COVERAGE_MATRIX.csv")
    val_stats = []
    for sid in (16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29):
        p = INTERIM_DIR / f"scenario{sid}_stats.json"
        if p.exists():
            val_stats.append(json.loads(p.read_text(encoding="utf-8")))
    df_val = pd.DataFrame(val_stats)

    aux_stats = index_non_blockage_multimodal((9, 31, 32, 33, 34))

    # Plot 3-panel Data Quality Dashboard
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: Sample count & blockage rate per blockage scenario
    ax = axes[0]
    x = np.arange(len(df_val))
    pos_rate = 100.0 * df_val["blocked_1"] / np.maximum(df_val["valid_labels"], 1)
    ax.bar(x, df_val["total_rows"] / 1000.0, color="#3b82f6", alpha=0.8, label="Total rows (k)")
    ax2 = ax.twinx()
    ax2.plot(x, pos_rate, color="#ef4444", marker="o", lw=1.8, label="Blocked %")
    ax.set_xticks(x)
    ax.set_xticklabels([f"s{int(s)}" for s in df_val["scenario_id"]], fontsize=8)
    ax.set_ylabel("Samples (thousands)")
    ax2.set_ylabel("Blocked (%)")
    ax.set_title("Blockage Scenarios: Volume & Class Imbalance")
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Modality Coverage Heatmap across all 33 scenarios
    ax = axes[1]
    mods = ["rgb", "mmwave_power", "gps", "lidar_2d", "lidar_3d", "radar", "blockage_label"]
    mat = cov[mods].astype(float).to_numpy()
    im = ax.imshow(mat.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(mods)))
    ax.set_yticklabels(["RGB", "Power", "GPS", "2D LiDAR", "3D LiDAR", "Radar", "Blockage"], fontsize=8)
    ax.set_xticks(np.arange(0, len(cov), 3))
    ax.set_xticklabels([f"s{int(s)}" for s in cov["scenario_id"].iloc[::3]], fontsize=7, rotation=45)
    ax.set_title("DeepSense 6G Modality Matrix (33 Archives)")

    # Panel 3: Sampling frequency across timestamped scenarios
    ax = axes[2]
    ts_cov = cov[cov["timestamp_available"] == True].copy()
    colors = ["#10b981" if b else "#6366f1" for b in ts_cov["blockage_label"]]
    ax.bar(np.arange(len(ts_cov)), ts_cov["sampling_hz"], color=colors, alpha=0.85)
    ax.axhline(10.0, color="#ef4444", ls="--", lw=1.2, label="10 Hz (0.1 s Nyq limit)")
    ax.set_xticks(np.arange(len(ts_cov)))
    ax.set_xticklabels([f"s{int(s)}" for s in ts_cov["scenario_id"]], fontsize=6, rotation=65)
    ax.set_ylabel("Sampling Rate (Hz)")
    ax.set_title("Native Cadence (Green=Blockage, Purple=Aux)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "data_quality_dashboard.png", dpi=160)
    plt.close(fig)

    dash = {
        "n_total_archives": int(len(cov)),
        "n_unique_blockage_scenarios": int(cov["supervised_blockage_usable"].sum()),
        "n_auxiliary_ssl_scenarios": int(cov["auxiliary_or_ssl_usable"].sum()),
        "blockage_scenarios": val_stats,
        "multimodal_auxiliary_scenarios": aux_stats,
    }
    atomic_write_json(dash, "reports/DATA_QUALITY_DASHBOARD.json")
    print("Saved reports/DATA_QUALITY_DASHBOARD.json and results/figures/data_quality_dashboard.png")


if __name__ == "__main__":
    build_dashboard()
