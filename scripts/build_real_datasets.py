"""Phase 5 & 6: Build normalized processed datasets and leakage-free split manifests for real data."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import BLOCKAGE_SCENARIOS, DUPLICATE_SCENARIOS
from geosense.data.real_features import (
    GPS_FEATS,
    LIDAR_FEATS,
    POWER_FEATS,
    REAL_HORIZON_COLS,
    SPLITS_ALL_SENSOR,
    SPLITS_MULTIMODAL,
    VISION_FEATS,
    apply_norm_stats,
    build_processed_scenario,
    fit_norm_stats,
)

TIMESTAMPED_SCENARIOS = [s for s in BLOCKAGE_SCENARIOS if s != 16]
FEAT_GROUPS = {
    "power": POWER_FEATS,
    "gps": GPS_FEATS,
    "lidar_2d": LIDAR_FEATS,
    "vision": VISION_FEATS,
}
AVAIL_MAP = {
    "power": "pwr_valid",
    "gps": "gps_ok",
    "lidar_2d": "lid_ok",
    "vision": "cam_ok",
}


def summarize_split(episodes: list[pd.DataFrame]) -> dict:
    df = pd.concat(episodes, ignore_index=True)
    valid_lbl = df["valid_label"].to_numpy(bool)
    onset = (df["blocked"] == 0).to_numpy()
    h_stats = {}
    for hc in REAL_HORIZON_COLS:
        y = df[hc].to_numpy(float)
        m = onset & ~np.isnan(y)
        h_stats[hc] = {"n": int(m.sum()), "pos": int((y[m] == 1).sum()), "pos_rate": round(float((y[m] == 1).mean()) if m.any() else 0.0, 5)}
    return {
        "scenarios": sorted(int(s) for s in df["scenario_id"].unique()),
        "n_episodes": int(df["episode_id"].nunique()),
        "episode_ids": sorted(df["episode_id"].unique().tolist()),
        "total_rows": int(len(df)),
        "valid_labels": int(valid_lbl.sum()),
        "blocked_1": int((df["blocked"] == 1).sum()),
        "unblocked_0": int((df["blocked"] == 0).sum()),
        "modality_availability": {k: round(float(df[v].mean()), 4) for k, v in AVAIL_MAP.items()},
        "horizon_onset_counts": h_stats,
    }


def build_split_bundle(name: str, split_spec: dict[str, tuple[int, ...]], all_eps: dict[int, list[pd.DataFrame]], out_dir: Path):
    raw_splits = {sp: [ep for sid in sids for ep in all_eps[sid]] for sp, sids in split_spec.items()}
    stats = fit_norm_stats(raw_splits["train"], FEAT_GROUPS, AVAIL_MAP)
    norm_splits = {sp: apply_norm_stats(eps, stats, FEAT_GROUPS, AVAIL_MAP) for sp, eps in raw_splits.items()}

    bundle_dir = out_dir / name
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for sp, eps in norm_splits.items():
        pd.to_pickle(eps, bundle_dir / f"{sp}_episodes.pkl")
    atomic_write_json(stats, bundle_dir / "norm_stats.json")
    manifest = {
        "bundle": name,
        "excluded_duplicates": DUPLICATE_SCENARIOS,
        "horizons": list(REAL_HORIZON_COLS),
        "feature_groups": FEAT_GROUPS,
        "avail_map": AVAIL_MAP,
        "splits": {sp: summarize_split(eps) for sp, eps in norm_splits.items()},
    }
    atomic_write_json(manifest, bundle_dir / "split_manifest.json")
    return manifest


def main():
    out_splits = Path("data/splits/real_data")
    out_splits.mkdir(parents=True, exist_ok=True)

    all_eps = {}
    for sid in TIMESTAMPED_SCENARIOS:
        all_eps[sid] = build_processed_scenario(sid, force=True)
        print(f"Processed s{sid:02d}: {len(all_eps[sid])} episodes, {sum(len(e) for e in all_eps[sid]):,} rows")

    # Also build s16 (non-timestamped) processed table for audit/auxiliary completeness
    build_processed_scenario(16, force=True)

    m_all = build_split_bundle("all_11_scenarios_sensor", SPLITS_ALL_SENSOR, all_eps, out_splits)
    # Build multimodal bundle only for scenarios that have vision features extracted
    vis_ready = {sid for sid in TIMESTAMPED_SCENARIOS if (Path("data/features/real_data") / f"vision_s{sid}.pkl").exists()}
    manifests = [m_all]
    if set(s for sids in SPLITS_MULTIMODAL.values() for s in sids).issubset(vis_ready):
        m_mm = build_split_bundle("multimodal_6_scenarios", SPLITS_MULTIMODAL, all_eps, out_splits)
        manifests.append(m_mm)
    else:
        print(f"Skipping multimodal_6_scenarios bundle until vision features exist for all of {SPLITS_MULTIMODAL}; currently have {sorted(vis_ready)}")

    # Write human-readable split report
    lines = [
        "# Phase 6: Leakage-Free Real-Data Split Definitions",
        "",
        f"* **Splitting Strategy:** Strict **scenario-level** holdout (`scenario22` excluded as duplicate of `scenario21`).",
        f"* **Supported Multi-Horizon Targets:** `y_0.5`, `y_1`, `y_2` (0.5 s, 1.0 s, 2.0 s). `0.1 s` is excluded because 8 of 11 timestamped scenarios have median sampling intervals `0.111–0.200 s > 0.1 s`; `s16` is excluded from time-horizon splits because it has no CSV timestamps.",
        "* **Normalization:** Z-score mean/std computed strictly from `train` split rows where each modality's availability mask `== 1`.",
        "",
    ]
    for m in manifests:
        lines += [
            f"## Bundle: `{m['bundle']}`",
            "",
            "| Split | Scenarios | Episodes | Total Rows | Valid Labels | Blocked (1) | Power Avail | GPS Avail | 2D LiDAR Avail | Vision Avail | `y_0.5` Pos (Rate) | `y_1` Pos (Rate) | `y_2` Pos (Rate) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
        for sp in ("train", "val", "test"):
            s = m["splits"][sp]
            av = s["modality_availability"]
            hs = s["horizon_onset_counts"]
            lines.append(
                f"| {sp} | {s['scenarios']} | {s['n_episodes']} | {s['total_rows']:,} | {s['valid_labels']:,} | {s['blocked_1']:,} | "
                f"{av['power']:.3f} | {av['gps']:.3f} | {av['lidar_2d']:.3f} | {av['vision']:.3f} | "
                f"{hs['y_0.5']['pos']:,} ({hs['y_0.5']['pos_rate']:.3f}) | "
                f"{hs['y_1']['pos']:,} ({hs['y_1']['pos_rate']:.3f}) | "
                f"{hs['y_2']['pos']:,} ({hs['y_2']['pos_rate']:.3f}) |"
            )
        lines.append("")
    Path("reports/data_splits_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved reports/data_splits_report.md")


if __name__ == "__main__":
    main()
