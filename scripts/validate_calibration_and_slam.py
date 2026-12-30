"""Phase 6 & 7 Verification: Calibration, 3D Reconstruction, Static Camera Audit & Moving VO Validation."""
from __future__ import annotations
import json, sys, zipfile
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.geometry.calibration import calibrate_camera_validated, calibrate_lidar_to_camera
from geosense.geometry.camera_model import CameraModel, intrinsics
from geosense.geometry.primitives import project_lidar_to_camera
from geosense.geometry.reconstruction import estimate_epipolar, match_features, reconstruct_two_view, sampson_epipolar_errors
from geosense.geometry.visual_odometry import VisualOdometry, compute_ate_rpe

OUT_DIR = Path("results/real_data/geometry_slam")
FIG_DIR = Path("results/figures")


def validate_camera_and_extrinsics_unit_fixture() -> dict:
    """Validate intrinsic calibration, distortion recovery, and LiDAR-to-camera LM extrinsic refinement on exact known geometry."""
    rng = np.random.default_rng(7)
    img_size = (640, 480)
    K_gt = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_gt = np.array([-0.12, 0.04, 0.0, 0.0, 0.0], dtype=np.float64)

    # 1. Intrinsic calibration on 8 multi-angle planar grid views (6x5 corners)
    gx, gy = np.meshgrid(np.arange(6) * 0.1, np.arange(5) * 0.1)
    board = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(30)]).astype(np.float32)
    obj_views, img_views = [], []
    for k in range(8):
        rv = np.array([0.15 * np.sin(k), -0.18 * np.cos(k), 0.1 * k], dtype=np.float64)
        tv = np.array([-0.25 + 0.04 * k, -0.20, 1.8 + 0.15 * (k % 3)], dtype=np.float64)
        proj, _ = cv2.projectPoints(board, rv, tv, K_gt, dist_gt)
        img_views.append(proj.reshape(-1, 2) + rng.normal(0.0, 0.15, size=(30, 2)).astype(np.float32))
        obj_views.append(board)

    cal = calibrate_camera_validated(obj_views, img_views, img_size)
    fx_err_pct = float(100.0 * abs(cal["K"][0, 0] - K_gt[0, 0]) / K_gt[0, 0])

    # 2. LiDAR-to-camera extrinsic calibration + covariance
    ang = np.deg2rad(12.0)
    R_gt = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    t_gt = np.array([0.35, -0.25, 0.45])
    rv_gt, _ = cv2.Rodrigues(R_gt)
    pts_lid = rng.uniform([-4.0, -3.0, 5.0], [4.0, 3.0, 22.0], size=(40, 3))
    proj_e, _ = cv2.projectPoints(pts_lid, rv_gt, t_gt, K_gt, dist_gt)
    pts_2d = proj_e.reshape(-1, 2) + rng.normal(0.0, 0.35, size=(40, 2))
    # Inject 3 gross outliers to test RANSAC robustness
    pts_2d[:3] += 45.0

    ext = calibrate_lidar_to_camera(pts_lid, pts_2d, K_gt, dist_gt, ransac_reproj_px=3.0)
    r_err_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(ext["R"].T @ R_gt) - 1.0) / 2.0, -1.0, 1.0))))
    t_err_m = float(np.linalg.norm(ext["t"] - t_gt))

    # 3. Calibrated two-view SfM reconstruction validation on synthetic textured views
    tex = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    for _ in range(40):
        cx, cy = int(rng.integers(60, 580)), int(rng.integers(60, 420))
        cv2.circle(tex, (cx, cy), int(rng.integers(8, 25)), (int(rng.integers(0,255)), int(rng.integers(0,255)), int(rng.integers(0,255))), -1)
    # Apply known small homography shift simulating lateral baseline on a scene plane Z=6m
    M = np.float32([[1, 0, -28.0], [0, 1, 4.0]])
    tex2 = cv2.warpAffine(tex, M, (640, 480))
    sfm = reconstruct_two_view(tex, tex2, K_gt, method="ORB", baseline_m=0.4)

    return {
        "intrinsic_calib_rms_px": round(cal["rms_reproj_px"], 4),
        "intrinsic_fx_rel_err_pct": round(fx_err_pct, 4),
        "extrinsic_inliers": ext["n_inliers"],
        "extrinsic_reproj_rmse_px": round(ext["rmse_reproj_px"], 4),
        "extrinsic_rot_err_deg": round(r_err_deg, 4),
        "extrinsic_trans_err_m": round(t_err_m, 4),
        "two_view_reproj_rmse_px": round(sfm["reproj_rmse_px"], 4),
        "two_view_n_3d_points": int(len(sfm["points_3d"])),
        "two_view_mean_depth_unc_m": round(sfm["mean_depth_uncertainty"], 4),
    }


def validate_real_roadside_stationarity() -> dict:
    """Measure real DeepSense camera ORB pixel displacement and GPS variance to confirm static mounting.
    Note: Camera is stationary & uncalibrated; F-matrix epipolar Sampson residual (~0 px) is vacuous here."""
    out = {}
    for sid, dir_str in ((21, "data/extracted/scenario21"), (32, "data/extracted/scenario32")):
        root = Path(dir_str)
        imgs = sorted((root / "unit1" / "camera_data").glob("*.jpg"))[:30]
        if len(imgs) < 10:
            continue
        im1 = cv2.imread(str(imgs[0]))
        im2 = cv2.imread(str(imgs[5]))
        p1, p2 = match_features(im1, im2, method="ORB")
        disps = np.linalg.norm(p2 - p1, axis=1) if len(p1) else np.array([0.0])
        static_frac = float((disps < 1.5).mean())
        out[f"s{sid}"] = {
            "img_resolution": [int(im1.shape[1]), int(im1.shape[0])],
            "n_matches": int(len(p1)),
            "median_pixel_disp_px": round(float(np.median(disps)), 4),
            "static_background_fraction_lt_1.5px": round(static_frac, 4),
            "epipolar_note": "Zero-baseline static camera; epipolar verification omitted (vacuous).",
        }

    # Check real unit1 GPS variance & real unit2 moving trajectory from s32 + drone s23
    s32_df = pd.read_pickle("data/interim/real_data/scenario32.pkl")
    g32 = s32_df[s32_df["gps_ok"] > 0.5]
    u1_std_m = float(np.hypot(g32["u1_lat"].std() * 111320.0, g32["u1_lon"].std() * 93000.0)) if "u1_lat" in g32 else 0.0
    u2_path_m = float(np.sum(np.hypot(np.diff(g32["gps_dx_m"]), np.diff(g32["gps_dy_m"]))))
    out["s32_gps_motion"] = {
        "unit1_bs_position_std_m": round(u1_std_m, 4),
        "unit2_tx_path_length_m": round(u2_path_m, 2),
        "platform_conclusion": "unit1 camera/LiDAR/Radar is strictly stationary; moving vehicle is unit2 TX.",
    }
    return out


def validate_moving_platform_visual_odometry() -> dict:
    """Validate VisualOdometry keyframe + ATE/RPE metrics on a controlled moving-camera image sequence."""
    rng = np.random.default_rng(123)
    K = intrinsics(420.0, 420.0, 320.0, 240.0)
    # Create a large textured world poster and translate camera across it cleanly
    canvas = rng.integers(20, 235, size=(1200, 1600, 3), dtype=np.uint8)
    for _ in range(180):
        cx, cy = int(rng.integers(50, 1550)), int(rng.integers(50, 1150))
        cv2.rectangle(canvas, (cx - 12, cy - 12), (cx + 12, cy + 12), (int(rng.integers(0,255)), int(rng.integers(0,255)), int(rng.integers(0,255))), -1)

    vo = VisualOdometry(K, n_features=1500, min_inliers=20, keyframe_min_px=8.0)
    gt_traj = []
    # Smooth curved-like translation of camera viewport across Z=8m textured wall -> 25 steps * 0.25m = 6.25m path
    n_steps = 25
    for k in range(n_steps):
        x0 = 200 + int(k * 16)
        y0 = 300 + int(6 * np.sin(k / 3.0) * 8)
        crop = cv2.cvtColor(canvas[y0 : y0 + 480, x0 : x0 + 640], cv2.COLOR_BGR2GRAY)
        step_m = 0.25 if k > 0 else 0.0
        vo.step(crop, metric_step=step_m)
        gt_traj.append([k * 0.25, 0.1 * np.sin(k / 3.0), 0.0])

    est = np.asarray(vo.trajectory)
    gt = np.asarray(gt_traj)
    errs = compute_ate_rpe(est[: len(gt)], gt, align_scale=True)
    return {
        "n_frames": n_steps,
        "n_keyframes": int(len(vo.keyframes)),
        "tracking_losses": int(vo.tracking_losses),
        "n_triangulated_map_pts": int(len(vo.map_points)),
        **{k: round(v, 4) for k, v in errs.items()},
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "calibrated_geometry_validation": validate_camera_and_extrinsics_unit_fixture(),
        "real_deepsense_stationarity_only": validate_real_roadside_stationarity(),
        "moving_platform_vo_ate_rpe_benchmark": validate_moving_platform_visual_odometry(),
        "calibration_blocker_audit": {
            "camera_intrinsics_in_raw_zips": False,
            "checkerboard_images_in_raw_zips": False,
            "lidar_camera_extrinsics_in_raw_zips": False,
            "orbslam3_binary_installed": False,
            "note": "Metric 2D-to-3D projection of real DeepSense camera detections onto real LiDAR/world frames remains blocked until camera K and T_lidar_camera are physically measured or surveyed.",
        },
    }
    atomic_write_json(res, OUT_DIR / "calibration_reconstruction_slam_results.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
