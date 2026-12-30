"""Phase 6.3: Two-view 3D reconstruction, epipolar estimation, DLT triangulation, and uncertainty."""
from __future__ import annotations
import numpy as np


def match_features(image1, image2, method="SIFT", ratio=0.75):
    import cv2
    m = method.upper()
    if m == "SIFT":
        detector = cv2.SIFT_create()
    elif m == "ORB":
        detector = cv2.ORB_create(nfeatures=3000)
    else:
        raise ValueError("method must be SIFT or ORB")
    g1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY) if image1.ndim == 3 else image1
    g2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY) if image2.ndim == 3 else image2
    k1, d1 = detector.detectAndCompute(g1, None)
    k2, d2 = detector.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return np.empty((0, 2)), np.empty((0, 2))
    norm = cv2.NORM_L2 if m == "SIFT" else cv2.NORM_HAMMING
    pairs = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    good = [ab[0] for ab in pairs if len(ab) == 2 and ab[0].distance < ratio * ab[1].distance]
    return np.float32([k1[x.queryIdx].pt for x in good]), np.float32([k2[x.trainIdx].pt for x in good])


def estimate_epipolar(points1, points2, *, threshold=1.0, confidence=0.999):
    import cv2
    F, mask = cv2.findFundamentalMat(np.asarray(points1, float), np.asarray(points2, float), cv2.FM_RANSAC, threshold, confidence)
    if F is None:
        raise RuntimeError("Fundamental matrix estimation failed")
    return F, mask.ravel().astype(bool)


def triangulate_dlt(P1, P2, points1, points2):
    import cv2
    a = np.asarray(points1, float)
    b = np.asarray(points2, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("points must be paired Nx2 arrays")
    X = cv2.triangulatePoints(np.asarray(P1, float), np.asarray(P2, float), a.T, b.T)
    X = X[:3] / np.where(np.abs(X[3:4]) < 1e-12, 1e-12, X[3:4])
    return X.T


def sampson_epipolar_errors(F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Compute Sampson algebraic distance (approx pixel^2) for matched points."""
    p1 = np.column_stack([np.asarray(pts1, float), np.ones(len(pts1))])
    p2 = np.column_stack([np.asarray(pts2, float), np.ones(len(pts2))])
    Fp1 = (F @ p1.T).T
    Ftp2 = (F.T @ p2.T).T
    num = np.sum(p2 * Fp1, axis=1) ** 2
    den = Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2 + 1e-12
    return np.sqrt(num / den)


def reconstruct_two_view(image1, image2, K, dist=None, method="SIFT", baseline_m: float | None = None):
    """Calibrated two-view SfM: undistort -> match -> Essential+pose -> DLT triangulation -> reprojection & uncertainty."""
    import cv2
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    p1, p2 = match_features(image1, image2, method=method)
    if len(p1) < 12:
        raise RuntimeError(f"Insufficient matches ({len(p1)}) for two-view reconstruction")
    if dist is not None:
        p1_u = cv2.undistortPoints(p1.reshape(-1, 1, 2), K_mat, np.asarray(dist, float), P=K_mat).reshape(-1, 2)
        p2_u = cv2.undistortPoints(p2.reshape(-1, 1, 2), K_mat, np.asarray(dist, float), P=K_mat).reshape(-1, 2)
    else:
        p1_u, p2_u = p1.astype(float), p2.astype(float)

    E, mask_e = cv2.findEssentialMat(p1_u, p2_u, K_mat, method=cv2.RANSAC, prob=0.999, threshold=1.5)
    if E is None or E.shape != (3, 3):
        raise RuntimeError("Essential matrix failed")
    n_inl, R, t, mask_pose = cv2.recoverPose(E, p1_u, p2_u, K_mat, mask=mask_e.copy())
    inl = mask_pose.ravel().astype(bool)
    if baseline_m is not None:
        t = t * float(baseline_m)

    P1 = K_mat @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K_mat @ np.hstack([R, t.reshape(3, 1)])
    X = triangulate_dlt(P1, P2, p1_u[inl], p2_u[inl])
    pos_depth = (X[:, 2] > 0.1) & (X[:, 2] < 250.0) & np.isfinite(X).all(axis=1)
    X_valid = X[pos_depth]

    # Reprojection errors in both views
    Xh = np.column_stack([X_valid, np.ones(len(X_valid))])
    pr1 = (P1 @ Xh.T).T; pr1 = pr1[:, :2] / pr1[:, 2:3]
    pr2 = (P2 @ Xh.T).T; pr2 = pr2[:, :2] / pr2[:, 2:3]
    err1 = np.linalg.norm(pr1 - p1_u[inl][pos_depth], axis=1)
    err2 = np.linalg.norm(pr2 - p2_u[inl][pos_depth], axis=1)

    # First-order triangulation depth uncertainty estimate: sigma_z ~= z^2 / (f * baseline) * sigma_px
    fx = float(K_mat[0, 0])
    b_norm = max(float(np.linalg.norm(t)), 1e-3)
    depth_std = (X_valid[:, 2] ** 2) / (fx * b_norm) * 1.0

    return {
        "R": R,
        "t": t.ravel(),
        "n_matches": int(len(p1)),
        "n_inliers": int(pos_depth.sum()),
        "points_3d": X_valid,
        "reproj_rmse_px": float(np.sqrt(0.5 * (np.mean(err1 ** 2) + np.mean(err2 ** 2)))) if len(X_valid) else float("nan"),
        "mean_depth_uncertainty": float(np.mean(depth_std)) if len(X_valid) else float("nan"),
    }
