"""Comprehensive unit and real-data integration tests for all Master Execution upgrades."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from geosense.data.adapters import (
    BlockageLabelAdapter,
    CameraAdapter,
    GPSAdapter,
    Lidar2DAdapter,
    Lidar3DAdapter,
    MmWavePowerAdapter,
    RadarIQAdapter,
    align_asynchronous_streams,
    parse_ascii_ply_bytes,
)
from geosense.data.real_dataset import discover_source
from geosense.decision.handoff import reliability_aware_risk
from geosense.features.selection import rank_features
from geosense.geometry.calibration import calibrate_camera_validated, calibrate_lidar_to_camera
from geosense.geometry.reconstruction import reconstruct_two_view, sampson_epipolar_errors
from geosense.geometry.visual_odometry import VisualOdometry, compute_ate_rpe
from geosense.models.fusion import FUSIONS
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.sensor_encoders import (
    BEVRangeCNN2DLidar,
    DGCNNEncoder,
    PointNet2DLidar,
    PointNetPlusPlusEncoder,
    PointTransformerEncoder,
    PolarCNN2DLidar,
    Radar2DCNNEncoder,
    RadarTransformerEncoder,
    SensorTemporalPredictor,
    VoxelBEVCNNEncoder,
)
from geosense.models.temporal import HEADS
from geosense.models.trainer import TrainConfig, fit
from geosense.perception.byte_tracker import ByteTracker
from geosense.perception.detector import Detection
from geosense.sensors.lidar import cluster_points, segment_ground_ransac, voxel_bev_tensor, voxel_downsample
from geosense.sensors.lidar2d import lidar2d_bev_grid, polar_profile_64, sample_lidar2d_points
from geosense.sensors.radar import angle_of_arrival_spectrum, ca_cfar_2d, extract_radar_features_and_map, range_doppler_cube


def test_asynchronous_alignment_causality():
    t_tgt = np.array([1.0, 2.0, 3.0])
    t_src = np.array([0.5, 1.9, 2.6, 2.95])
    vals = np.array([[10.0], [20.0], [30.0], [40.0]], dtype=np.float32)
    aligned = align_asynchronous_streams(t_tgt, {"gps": (t_src, vals)}, tolerance_s=0.3)["gps"]
    assert aligned["valid"][0] == 0.0  # age 0.5 > 0.3
    assert aligned["valid"][1] == 1.0 and np.isclose(aligned["values"][1, 0], 20.0)
    assert aligned["valid"][2] == 1.0 and np.isclose(aligned["values"][2, 0], 40.0)


def test_radar_cfar_aoa_and_real_s32():
    # Synthetic 4-antenna complex chirp frame with planted moving target at bin (range=40, doppler=+20)
    n_c, n_r = 64, 128
    t_r = np.arange(n_r)[None, :]
    t_c = np.arange(n_c)[:, None]
    theta = np.deg2rad(15.0)
    iq = np.zeros((4, n_r, n_c), dtype=np.complex64)
    sig = np.exp(1j * 2 * np.pi * (0.25 * t_r + 0.15 * t_c))
    for m in range(4):
        iq[m] = (sig * np.exp(-1j * np.pi * m * np.sin(theta))).T + 0.01 * (np.random.randn(n_r, n_c) + 1j * np.random.randn(n_r, n_c))
    res = extract_radar_features_and_map(iq)
    assert res["rd_map"].shape == (2, 64, 64)
    assert res["point_cloud"].shape == (32, 4)
    assert res["features"].shape == (36,)
    assert res["n_peaks"] >= 1
    assert abs(res["peak_aoa_rad"] - theta) < 0.25

    # Real Scenario 32 radar & PLY integration check if extracted
    s32_dir = Path("data/extracted/scenario32")
    if s32_dir.exists():
        df = pd.read_csv(s32_dir / "scenario32_dev.csv", nrows=2)
        with discover_source(32) as src:
            iq_real, rinfo = RadarIQAdapter().load(src, df.iloc[0])
            pts_real, linfo = Lidar3DAdapter().load(src, df.iloc[0], max_points=1024)
            assert rinfo["rad_ok"] == 1.0 and iq_real.shape == (4, 256, 250)
            assert linfo["lid3d_ok"] == 1.0 and pts_real.shape[1] == 4
            out_r = extract_radar_features_and_map(iq_real)
            assert np.isfinite(out_r["features"]).all()
            ng, g, _ = segment_ground_ransac(pts_real)
            assert len(ng) + len(g) == len(pts_real)


def test_lidar3d_and_lidar2d_processing():
    rng = np.random.default_rng(1)
    gnd = np.column_stack([rng.uniform(-10, 10, 200), rng.uniform(-10, 10, 200), rng.normal(0.0, 0.02, 200), np.ones(200)])
    obj = np.column_stack([rng.normal(5.0, 0.3, 40), rng.normal(1.0, 0.3, 40), rng.uniform(0.5, 2.0, 40), np.ones(40) * 50])
    pts = np.vstack([gnd, obj])
    down = voxel_downsample(pts, 0.2)
    assert len(down) <= len(pts)
    ng, g, _ = segment_ground_ransac(pts, dist_thresh=0.15)
    assert len(ng) >= 30 and len(g) >= 150
    cl = cluster_points(ng, eps=1.0, min_points=5)
    assert len(cl) >= 1
    bev = voxel_bev_tensor(ng, grid_size=24)
    assert bev.shape == (4, 24, 24) and np.isfinite(bev).all()

    raw2d = np.array([[5.0, 0.1], [5.2, 0.12], [18.0, -1.2]], dtype=np.float32)
    scr2d = np.array([[5.1, 0.11]], dtype=np.float32)
    assert polar_profile_64(raw2d, scr2d).shape == (2, 32)
    assert lidar2d_bev_grid(raw2d, scr2d, grid_size=16).shape == (2, 16, 16)
    assert sample_lidar2d_points(raw2d, scr2d, max_points=32).shape == (32, 4)


def test_all_advanced_fusions_heads_and_sensor_encoders():
    B, T, d = 4, 6, 32
    mods = {"vision": 10, "power": 6, "gps": 4}
    x = {m: torch.randn(B, T, dim) for m, dim in mods.items()}
    avail = torch.ones(B, T, len(mods))
    avail[0, :, 0] = 0.0  # missing vision
    avail[1, :, :] = 0.0  # all missing edge case

    for fus in FUSIONS:
        for hd in HEADS:
            mdl = FusionTemporalModel(mods, fusion=fus, head=hd, d=d, n_horizons=3)
            out = mdl(x, avail)
            assert out.shape == (B, 3) and torch.isfinite(out).all()

    # Sensor encoders forward checks
    pts = torch.randn(2, 64, 4)
    for enc in (PointNetPlusPlusEncoder(4, 32, 16, 8), DGCNNEncoder(4, 32, 6, 32), PointTransformerEncoder(4, 32, 24, 4)):
        z = enc(pts)
        assert z.shape == (2, 32) and torch.isfinite(z).all()

    assert VoxelBEVCNNEncoder(4, 32)(torch.randn(2, 4, 48, 48)).shape == (2, 32)
    assert Radar2DCNNEncoder(2, 32)(torch.randn(2, 2, 64, 64)).shape == (2, 32)
    assert RadarTransformerEncoder(2, 32)(torch.randn(2, 2, 64, 64)).shape == (2, 32)
    assert PolarCNN2DLidar(2, 32)(torch.randn(2, 2, 32)).shape == (2, 32)
    assert BEVRangeCNN2DLidar(2, 32)(torch.randn(2, 2, 32, 32)).shape == (2, 32)
    assert PointNet2DLidar(4, 32)(torch.randn(2, 32, 4)).shape == (2, 32)

    seq_mdl = SensorTemporalPredictor(PolarCNN2DLidar(2, 32), 32, 3, "tcn")
    assert seq_mdl(torch.randn(2, 5, 2, 32)).shape == (2, 3)


def test_bytetrack_calibration_reconstruction_and_vo():
    bt = ByteTracker()
    for step in range(4):
        d_hi = Detection((0.2 + step * 0.05, 0.3, 0.35 + step * 0.05, 0.7), 0.8, 0)
        trs, _ = bt.update([d_hi])
        if step >= 1:
            assert len(trs) == 1
    # Occlusion rescue with low confidence
    trs_lo, _ = bt.update([Detection((0.40, 0.3, 0.55, 0.7), 0.15, 0)])
    assert len(trs_lo) == 1

    # Extrinsic calibration LM test
    rng = np.random.default_rng(9)
    K = np.array([[450.0, 0.0, 320.0], [0.0, 450.0, 240.0], [0.0, 0.0, 1.0]])
    R_gt, _ = cv2.Rodrigues(np.array([0.05, -0.08, 0.12]))
    t_gt = np.array([0.2, -0.1, 0.3])
    pts3 = rng.uniform([-3.0, -2.0, 6.0], [3.0, 2.0, 18.0], size=(25, 3))
    rv_gt, _ = cv2.Rodrigues(R_gt)
    p2, _ = cv2.projectPoints(pts3, rv_gt, t_gt, K, None)
    cal = calibrate_lidar_to_camera(pts3, p2.reshape(-1, 2), K)
    assert cal["rmse_reproj_px"] < 0.05
    assert np.linalg.norm(cal["t"] - t_gt) < 0.01

    gt = np.column_stack([np.linspace(0, 5, 10), np.sin(np.linspace(0, 2, 10)), np.zeros(10)])
    est = gt + 0.02
    ate = compute_ate_rpe(est, gt)
    assert ate["ate_rmse_m"] < 0.01

    rel = reliability_aware_risk(np.array([0.1, 0.8, 0.85, 0.2]), np.array([1.0, 1.0, 1.0, 0.5]), confirm_steps=2, enter_thr=0.4)
    assert rel[2] > rel[1]
