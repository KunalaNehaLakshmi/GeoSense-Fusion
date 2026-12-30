"""Phase 7 (Geometry/Sensor validation on real non-blockage multimodal data):
Validates `sensors/radar.py`, `sensors/lidar.py`, `RadarEncoder`, and `LiDARPointEncoder`
using genuine 3D LiDAR (.ply) and 4-antenna complex Radar (.npy) samples from Scenario 32.
Note: Scenario 32 has no blockage labels; this validates sensor parsing, clustering,
range-Doppler FFT, clutter removal, and neural encoder forward passes on real measurements only.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.models.sensor_encoders import LiDARPointEncoder, RadarEncoder
from geosense.sensors.lidar import cluster_points, filter_points
from geosense.sensors.radar import range_doppler_map, remove_static_clutter


def load_ascii_ply_xyzi(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        in_header = True
        n_verts = 0
        for line in f:
            s = line.strip()
            if s.startswith("element vertex"):
                n_verts = int(s.split()[-1])
            elif s == "end_header":
                in_header = False
                break
        if in_header:
            raise ValueError(f"Malformed PLY header: {path}")
        arr = np.loadtxt(f, dtype=np.float32, max_rows=n_verts)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[:, :4]


def main():
    root = Path("data/extracted/scenario32")
    csv_path = root / "scenario32_dev.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Extract scenario32 first: missing {csv_path}")
    df = pd.read_csv(csv_path)
    sample_idx = np.linspace(0, len(df) - 1, 20, dtype=int)

    lidar_clouds = []
    radar_maps = []
    lidar_stats = []
    radar_stats = []
    for i in sample_idx:
        row = df.iloc[int(i)]
        ply_path = root / str(row["unit1_lidar"]).lstrip("./")
        rad_path = root / str(row["unit1_radar"]).lstrip("./")

        pts = load_ascii_ply_xyzi(ply_path)
        filt = filter_points(pts, minimum=(-80, -80, -3), maximum=(80, 80, 10))
        # Downsample deterministically for clustering & PointNet encoder batching
        if len(filt) > 1024:
            step = len(filt) // 1024
            sub = filt[::step][:1024]
        else:
            sub = filt
        clusters = cluster_points(sub[:, :3], eps=0.9, min_points=5)
        lidar_stats.append({"raw_pts": int(len(pts)), "filtered_pts": int(len(filt)), "clusters": int(len(clusters))})
        pad = np.zeros((1024, 4), dtype=np.float32)
        pad[:len(sub)] = sub
        lidar_clouds.append(pad)

        iq = np.load(rad_path)  # (4, 256, 250) complex64
        # Compute 2D range-Doppler map on antenna 0 via sensors.radar.range_doppler_map
        rd = range_doppler_map(iq[0].T)  # (250 chirps, 256 range bins) -> (250, 256)
        rd_clean = remove_static_clutter(rd)
        radar_maps.append(rd_clean.mean(axis=0).astype(np.float32))
        radar_stats.append({"iq_shape": list(iq.shape), "rd_max": float(rd.max()), "rd_clean_std": float(rd_clean.std())})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lid_enc = LiDARPointEncoder(in_channels=4, hidden=64, out=128).to(device).eval()
    rad_enc = RadarEncoder(in_features=radar_maps[0].shape[0], hidden=64, out=128).to(device).eval()

    x_lid = torch.as_tensor(np.stack(lidar_clouds), device=device)
    mask_lid = (x_lid.abs().sum(dim=-1) > 0)
    x_rad = torch.as_tensor(np.stack(radar_maps), device=device)

    with torch.no_grad():
        z_lid = lid_enc(x_lid, mask=mask_lid)
        z_rad = rad_enc(x_rad)

    out = {
        "scenario": 32,
        "note": "Non-blockage multimodal scenario used only to validate real 3D .ply LiDAR and 4-antenna .npy Radar processing and neural encoders.",
        "n_samples_tested": len(sample_idx),
        "device": str(device),
        "lidar_summary": {
            "mean_raw_points": float(np.mean([s["raw_pts"] for s in lidar_stats])),
            "mean_filtered_points": float(np.mean([s["filtered_pts"] for s in lidar_stats])),
            "mean_clusters_on_1024_subsample": float(np.mean([s["clusters"] for s in lidar_stats])),
            "encoder_out_shape": list(z_lid.shape),
            "encoder_finite": bool(torch.isfinite(z_lid).all().item()),
        },
        "radar_summary": {
            "iq_shape": radar_stats[0]["iq_shape"],
            "mean_rd_peak": float(np.mean([s["rd_max"] for s in radar_stats])),
            "encoder_out_shape": list(z_rad.shape),
            "encoder_finite": bool(torch.isfinite(z_rad).all().item()),
        },
    }
    atomic_write_json(out, "results/real_data/scenario32_radar_lidar_validation.json")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
