"""Phase 6: Camera intrinsic calibration, LiDAR-camera extrinsic optimization, and validation utilities."""
from __future__ import annotations
import numpy as np


def calibrate_camera(object_points, image_points, image_size):
    import cv2
    obj = [np.asarray(x, np.float32) for x in object_points]
    img = [np.asarray(x, np.float32) for x in image_points]
    if len(obj) < 3 or len(obj) != len(img):
        raise ValueError("Need >=3 paired calibration views")
    return cv2.calibrateCamera(obj, img, tuple(image_size), None, None)


def calibrate_camera_validated(object_points, image_points, image_size):
    """Run intrinsic+distortion calibration and return detailed per-view reprojection validation."""
    import cv2
    rms, K, dist, rvecs, tvecs = calibrate_camera(object_points, image_points, image_size)
    view_errors = []
    for obj, img, rv, tv in zip(object_points, image_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(np.asarray(obj, np.float32), rv, tv, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - np.asarray(img, np.float32).reshape(-1, 2), axis=1)
        view_errors.append(float(np.sqrt(np.mean(err ** 2))))
    return {
        "rms_reproj_px": float(rms),
        "K": K,
        "dist": dist.ravel(),
        "rvecs": rvecs,
        "tvecs": tvecs,
        "per_view_rmse_px": view_errors,
        "max_view_rmse_px": float(max(view_errors)),
    }


def calibrate_lidar_to_camera(
    points_3d: np.ndarray,
    image_points_2d: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray | None = None,
    ransac_reproj_px: float = 4.0,
) -> dict:
    """Estimate 4x4 LiDAR-to-camera rigid extrinsic transform T_cam_lidar with RANSAC PnP + Levenberg-Marquardt refinement + covariance."""
    import cv2
    from scipy.optimize import least_squares

    pts3 = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    pts2 = np.asarray(image_points_2d, dtype=np.float64).reshape(-1, 2)
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_vec = np.zeros(5, dtype=np.float64) if dist is None else np.asarray(dist, dtype=np.float64).ravel()
    if len(pts3) < 6 or len(pts3) != len(pts2):
        raise ValueError("Need >= 6 paired 3D-2D correspondences for extrinsic calibration")

    ok, rvec0, tvec0, inliers = cv2.solvePnPRansac(
        pts3, pts2, K_mat, dist_vec,
        reprojectionError=ransac_reproj_px, iterationsCount=500, flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 4:
        raise RuntimeError("RANSAC PnP failed during LiDAR-camera extrinsic calibration")
    inl = inliers.ravel()

    def _res(params):
        rv = params[:3].reshape(3, 1)
        tv = params[3:6].reshape(3, 1)
        proj, _ = cv2.projectPoints(pts3[inl], rv, tv, K_mat, dist_vec)
        return (proj.reshape(-1, 2) - pts2[inl]).ravel()

    opt = least_squares(_res, np.r_[rvec0.ravel(), tvec0.ravel()], method="lm")
    rv_opt = opt.x[:3].reshape(3, 1)
    tv_opt = opt.x[3:6].reshape(3, 1)
    R_opt, _ = cv2.Rodrigues(rv_opt)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_opt
    T[:3, 3] = tv_opt.ravel()

    res_px = opt.fun.reshape(-1, 2)
    err_norm = np.linalg.norm(res_px, axis=1)
    rmse_px = float(np.sqrt(np.mean(err_norm ** 2)))
    dof = max(len(opt.fun) - 6, 1)
    sigma2 = float(np.sum(opt.fun ** 2) / dof)
    try:
        cov6 = np.linalg.inv(opt.jac.T @ opt.jac + 1e-12 * np.eye(6)) * sigma2
        param_std = np.sqrt(np.maximum(np.diag(cov6), 0.0))
    except np.linalg.LinAlgError:
        param_std = np.full(6, np.nan)

    return {
        "T_cam_lidar": T,
        "R": R_opt,
        "t": tv_opt.ravel(),
        "inliers": inl,
        "n_inliers": int(len(inl)),
        "rmse_reproj_px": rmse_px,
        "rot_std_rad": param_std[:3],
        "trans_std_m": param_std[3:6],
    }


def estimate_homography(image_points, ground_points, method="ransac", threshold=3.0):
    import cv2
    src = np.asarray(image_points, float)
    dst = np.asarray(ground_points, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("Need >=4 paired Nx2 points")
    flag = cv2.RANSAC if method.lower() == "ransac" else 0
    H, mask = cv2.findHomography(src, dst, flag, threshold)
    if H is None:
        raise RuntimeError("Homography estimation failed")
    return H, mask.ravel().astype(bool)


def stereo_rectify(K1, d1, K2, d2, image_size, R, T):
    import cv2
    return cv2.stereoRectify(
        np.asarray(K1, float), np.asarray(d1, float),
        np.asarray(K2, float), np.asarray(d2, float),
        tuple(image_size), np.asarray(R, float), np.asarray(T, float),
    )
