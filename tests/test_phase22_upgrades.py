"""Unit tests for Phase 22 upgrades: Radar Angle-Doppler, PoseGraphSLAM loop closure/BA, and calibration checkpointing."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from geosense.geometry.camera_model import intrinsics
from geosense.geometry.slam import check_orbslam3_availability
from geosense.geometry.visual_odometry import PoseGraphSLAM, compute_ate_rpe
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.trainer import TrainConfig, fit, load_checkpoint_into_model, predict_proba
from geosense.sensors.radar import angle_doppler_map, extract_radar_features_and_map, range_doppler_cube


def test_radar_angle_doppler_map_shape_and_beamforming():
    rng = np.random.default_rng(7)
    n_ant, n_samples, n_chirps = 4, 256, 64
    sin_theta = 0.4
    k = np.arange(n_ant, dtype=np.float32)[:, None, None]
    r = np.arange(n_samples, dtype=np.float32)[None, :, None]
    c = np.arange(n_chirps, dtype=np.float32)[None, None, :]
    phase = 2.0 * np.pi * (0.12 * r + 0.18 * c) - np.pi * k * sin_theta
    iq = (np.exp(1j * phase) + 0.05 * (rng.standard_normal((n_ant, n_samples, n_chirps)) + 1j * rng.standard_normal((n_ant, n_samples, n_chirps)))).astype(np.complex64)

    cube = range_doppler_cube(iq, window=True, remove_clutter=True)
    ad = angle_doppler_map(cube, n_angles=64)
    assert ad.shape == (64, n_chirps)
    assert np.isfinite(ad).all() and ad.min() >= 0.0

    # Peak angle index should align close to sin_theta = 0.4
    peak_ang_idx = int(np.unravel_index(np.argmax(ad), ad.shape)[0])
    sin_est = float(np.linspace(-1.0, 1.0, 64)[peak_ang_idx])
    assert abs(sin_est - sin_theta) < 0.15

    feat_out = extract_radar_features_and_map(iq)
    assert feat_out["rd_map"].shape == (2, 64, 64)
    assert feat_out["ad_map"].shape == (1, 64, 64)
    assert np.isfinite(feat_out["ad_map"]).all()


def test_pose_graph_slam_loop_closure_and_orbslam3_check():
    avail = check_orbslam3_availability()
    assert "installed" in avail and isinstance(avail["required_external_deps"], list)

    rng = np.random.default_rng(11)
    K = intrinsics(420.0, 420.0, 320.0, 240.0)
    canvas = rng.integers(30, 225, size=(900, 1200, 3), dtype=np.uint8)
    for _ in range(150):
        cx, cy = int(rng.integers(30, 1170)), int(rng.integers(30, 870))
        cv2.circle(canvas, (cx, cy), int(rng.integers(8, 22)), (int(rng.integers(0, 255)), int(rng.integers(0, 255)), int(rng.integers(0, 255))), -1)

    slam = PoseGraphSLAM(K, n_features=1200, min_inliers=15, keyframe_min_px=8.0, loop_min_gap=4, loop_min_inliers=18)
    # Out-and-back loop path across the textured canvas -> final frame returns to origin
    xs = list(range(200, 360, 20)) + list(range(320, 180, -20))
    gt = [[(x - 200) * 0.015, 0.0, 0.0] for x in xs]
    for idx, x0 in enumerate(xs):
        crop = cv2.cvtColor(canvas[200:680, x0:x0 + 640], cv2.COLOR_BGR2GRAY)
        step_m = 0.0 if idx == 0 else 0.30
        slam.step(crop, metric_step=step_m)

    assert len(slam.kf_indices) >= 3
    opt = slam.optimize_pose_graph()
    assert len(slam.trajectory) == len(gt)
    errs = compute_ate_rpe(np.asarray(slam.trajectory), np.asarray(gt), align_scale=True)
    assert np.isfinite(errs["ate_rmse_m"]) and opt["n_poses"] == len(gt)


def test_trainer_persists_best_model_and_calibration_roundtrip(tmp_path):
    rng = np.random.default_rng(5)
    dims = {"a": 4, "b": 4}
    def _mk(n, s):
        r = np.random.default_rng(s)
        y = (r.random(n) < 0.25).astype(np.float32)
        xa = r.normal(0, 1, (n, 6, 4)).astype(np.float32)
        xa[:, :, 0] += 2.2 * y[:, None]
        xb = r.normal(0, 1, (n, 6, 4)).astype(np.float32)
        return {"x": {"a": xa, "b": xb}, "y": np.c_[y, y, y], "avail": np.ones((n, 6, 2), np.float32), "meta": np.zeros((n, 3)), "names": ["a", "b"]}

    tr, va, te = _mk(300, 0), _mk(150, 1), _mk(150, 2)
    ck = tmp_path / "m.pt"
    m1 = FusionTemporalModel(dims, "gated", "gru", d=16)
    fit(m1, tr, va, TrainConfig(epochs=6, patience=2, seed=0), ckpt_path=ck)
    p1 = predict_proba(m1, te)

    m2 = FusionTemporalModel(dims, "gated", "gru", d=16)
    loaded = load_checkpoint_into_model(m2, ck)
    assert loaded.get("calibration") is not None
    p2 = predict_proba(m2, te)
    assert np.allclose(p1, p2, atol=1e-6)
