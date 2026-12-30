"""Export a combined real-data CSV from processed real scenarios for exploratory/training notebooks."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.data.real_features import (
    GPS_FEATS,
    LIDAR_FEATS,
    POWER_FEATS,
    VISION_FEATS,
    build_processed_scenario,
)


def main():
    eps = []
    for sid in (21, 24):
        eps.extend(build_processed_scenario(sid, force=True))
    df = pd.concat(eps, ignore_index=True)
    # Construct valid ISO UTC timestamps per episode starting from 2023-01-01 + sid days so chronological_split & pd.to_datetime work cleanly
    base = pd.Timestamp("2023-01-01T00:00:00Z")
    offsets = df["scenario_id"].to_numpy() * 86400.0 + df["episode_num"].to_numpy() * 3600.0 + df["t_sec"].to_numpy()
    df["timestamp_utc"] = (base + pd.to_timedelta(offsets, unit="s")).astype(str)
    # Keep only rows with valid non-NaN binary target y_1 (and blocked in {0, 1})
    df = df[df["valid_label"] & df["y_1"].notna()].copy()
    df["y_1_int"] = df["y_1"].astype(int)
    out = Path("data/processed/real_data/notebook_real_sample.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = (
        ["scenario_id", "episode_id", "sample_index", "timestamp_utc", "t_sec", "blocked", "y_0.5", "y_1", "y_2", "y_1_int",
         "pwr_valid", "gps_ok", "lid_ok", "cam_ok"]
        + POWER_FEATS + GPS_FEATS + LIDAR_FEATS + VISION_FEATS
    )
    df[cols].to_csv(out, index=False)
    print(f"Exported {len(df):,} real rows across {df['episode_id'].nunique()} episodes -> {out}")


if __name__ == "__main__":
    main()
