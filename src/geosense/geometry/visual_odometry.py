"""Phase 7: Monocular Visual Odometry with keyframe management, drift/loss stats, and ATE/RPE evaluation.

Note: In DeepSense 6G datasets (`data/raw/`), `unit1` cameras/LiDARs are stationary roadside mounts
(`unit1_loc` GPS span = 0.0 m). SLAM is NOT forced onto stationary infrastructure cameras; instead,
moving-platform visual odometry is validated on calibrated moving-camera benchmarks while real
roadside sequences are verified for camera stationarity via epipolar/optical-displacement checks.
"""
from __future__ import annotations
import numpy as np


def relative_pose_from_matches(pts1, pts2, K, ransac_thresh=1.0):
    import cv2
    p1 = np.asarray(pts1, np.float64)
    p2 = np.asarray(pts2, np.float64)
    if len(p1) < 8:
        raise ValueError("Need >= 8 matches")
    if float(np.median(np.linalg.norm(p2 - p1, axis=1))) < 1e-3:
        raise RuntimeError("Degenerate near-zero baseline between matched points")
    try:
        E, mask = cv2.findEssentialMat(p1, p2, np.asarray(K, np.float64), method=cv2.RANSAC, prob=0.999, threshold=ransac_thresh)
    except cv2.error as exc:
        raise RuntimeError(f"Essential matrix estimation failed: {exc}") from exc
    if E is None or E.shape != (3, 3):
        raise RuntimeError("Essential matrix estimation failed")
    _, R, t, mask2 = cv2.recoverPose(E, p1, p2, np.asarray(K, np.float64), mask=mask.copy())
    return R, t.ravel(), mask2.ravel().astype(bool)


def compute_ate_rpe(est_traj: np.ndarray, gt_traj: np.ndarray, align_scale: bool = False) -> dict[str, float]:
    """Compute Absolute Trajectory Error (ATE RMSE) and Relative Pose Error (RPE RMSE) after Umeyama alignment."""
    est = np.asarray(est_traj, dtype=np.float64)
    gt = np.asarray(gt_traj, dtype=np.float64)
    if len(est) != len(gt) or len(est) < 3:
        raise ValueError("Trajectories must have equal length >= 3")

    mu_e = est.mean(axis=0)
    mu_g = gt.mean(axis=0)
    ec = est - mu_e
    gc = gt - mu_g
    H = (ec.T @ gc) / len(est)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    if align_scale:
        var_e = float(np.sum(ec ** 2) / len(est))
        scale = float(np.sum(S * np.array([1.0, 1.0, d])) / max(var_e, 1e-12))
    else:
        scale = 1.0
    t = mu_g - scale * (R @ mu_e)
    aligned = scale * (est @ R.T) + t

    ate = np.linalg.norm(aligned - gt, axis=1)
    rpe_vec = np.diff(aligned, axis=0) - np.diff(gt, axis=0)
    rpe = np.linalg.norm(rpe_vec, axis=1)
    path_len = float(np.sum(np.linalg.norm(np.diff(gt, axis=0), axis=1)))
    return {
        "ate_rmse_m": float(np.sqrt(np.mean(ate ** 2))),
        "ate_mean_m": float(np.mean(ate)),
        "rpe_rmse_m": float(np.sqrt(np.mean(rpe ** 2))),
        "final_drift_m": float(ate[-1]),
        "drift_pct_of_path": float(100.0 * ate[-1] / max(path_len, 1e-6)),
        "scale_est": float(scale),
        "path_length_m": path_len,
    }


class VisualOdometry:
    def __init__(self, K, n_features=2000, min_inliers=25, keyframe_min_px=12.0):
        import cv2
        self.K = np.asarray(K, float)
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.min_inliers = min_inliers
        self.keyframe_min_px = keyframe_min_px
        self.prev = None
        self.R = np.eye(3)
        self.t = np.zeros(3)
        self.trajectory = [self.t.copy()]
        self.keyframes = [0]
        self.map_points = []
        self.tracking_losses = 0
        self.frame_idx = 0

    def step(self, gray, metric_step=None):
        """Feed next frame with optional external metric translation step (e.g. speed*dt)."""
        self.frame_idx += 1
        kp, des = self.orb.detectAndCompute(gray, None)
        info = {"tracked": False, "inliers": 0, "is_keyframe": False, "median_parallax_px": 0.0}
        if self.prev is not None and des is not None and self.prev[1] is not None:
            matches = self.matcher.match(self.prev[1], des)
            if len(matches) >= self.min_inliers:
                p1 = np.float32([self.prev[0][m.queryIdx].pt for m in matches])
                p2 = np.float32([kp[m.trainIdx].pt for m in matches])
                parallax = float(np.median(np.linalg.norm(p2 - p1, axis=1)))
                info["median_parallax_px"] = parallax
                try:
                    R, t, inl = relative_pose_from_matches(p1, p2, self.K)
                    info["inliers"] = int(inl.sum())
                    if info["inliers"] >= self.min_inliers:
                        s = 1.0 if metric_step is None else float(metric_step)
                        self.t = self.t + self.R @ (-R.T @ t) * s
                        self.R = self.R @ R.T
                        self.trajectory.append(self.t.copy())
                        info["tracked"] = True
                        if parallax >= self.keyframe_min_px:
                            self.keyframes.append(self.frame_idx)
                            info["is_keyframe"] = True
                            self._triangulate(p1[inl], p2[inl], R, t * s)
                        self.prev = (kp, des)
                        return info
                except (RuntimeError, ValueError):
                    pass
            self.tracking_losses += 1
            self.trajectory.append(self.t.copy())
        self.prev = (kp, des)
        return info

    def _triangulate(self, p1, p2, R, t):
        import cv2
        P1 = self.K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = self.K @ np.hstack([R, t.reshape(3, 1)])
        X = cv2.triangulatePoints(P1, P2, p1.T.astype(float), p2.T.astype(float))
        X = (X[:3] / np.where(np.abs(X[3:4]) < 1e-9, 1e-9, X[3:4])).T
        ok = np.isfinite(X).all(axis=1) & (X[:, 2] > 0.1) & (X[:, 2] < 200.0)
        self.map_points.extend((self.R @ X[ok].T).T + self.t)


def _se3_log_translation_and_rot(R_err: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation residual into a 3D rotation vector."""
    import cv2
    rv, _ = cv2.Rodrigues(np.asarray(R_err, dtype=np.float64))
    return rv.ravel()


class PoseGraphSLAM:
    """Moving-camera SLAM combining ORB tracking, keyframe triangulation, loop-closure detection, and nonlinear pose-graph BA."""

    def __init__(
        self,
        K,
        n_features: int = 2000,
        min_inliers: int = 20,
        keyframe_min_px: float = 10.0,
        loop_min_gap: int = 8,
        loop_min_inliers: int = 25,
    ):
        import cv2
        self.K = np.asarray(K, dtype=np.float64)
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.min_inliers = int(min_inliers)
        self.keyframe_min_px = float(keyframe_min_px)
        self.loop_min_gap = int(loop_min_gap)
        self.loop_min_inliers = int(loop_min_inliers)

        self.prev = None
        self.R = np.eye(3, dtype=np.float64)
        self.t = np.zeros(3, dtype=np.float64)
        self.raw_trajectory = [self.t.copy()]
        self.trajectory = [self.t.copy()]
        self.kf_indices: list[int] = []
        self.kf_descriptors: list[np.ndarray] = []
        self.kf_keypoints: list = []
        self.kf_rotations: list[np.ndarray] = []
        self.odom_edges: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        self.loop_edges: list[tuple[int, int, np.ndarray, np.ndarray, int]] = []
        self.map_points: list[np.ndarray] = []
        self.tracking_losses = 0
        self.frame_idx = 0

    def step(self, gray: np.ndarray, metric_step: float | None = None) -> dict:
        import cv2
        kp, des = self.orb.detectAndCompute(gray, None)
        info = {
            "tracked": False,
            "inliers": 0,
            "is_keyframe": False,
            "loop_closed": False,
            "loop_target_kf": None,
        }
        if self.frame_idx == 0:
            self.kf_indices.append(0)
            self.kf_keypoints.append(kp)
            self.kf_descriptors.append(des)
            self.kf_rotations.append(self.R.copy())
            self.prev = (kp, des)
            self.frame_idx += 1
            info["tracked"] = True
            info["is_keyframe"] = True
            return info

        step_s = 1.0 if metric_step is None else float(metric_step)
        tracked = False
        if self.prev is not None and des is not None and self.prev[1] is not None:
            matches = self.matcher.match(self.prev[1], des)
            if len(matches) >= self.min_inliers:
                p1 = np.float32([self.prev[0][m.queryIdx].pt for m in matches])
                p2 = np.float32([kp[m.trainIdx].pt for m in matches])
                parallax = float(np.median(np.linalg.norm(p2 - p1, axis=1)))
                try:
                    R_rel, t_rel, inl = relative_pose_from_matches(p1, p2, self.K)
                    n_inl = int(inl.sum())
                    info["inliers"] = n_inl
                    if n_inl >= self.min_inliers:
                        t_step = (-R_rel.T @ t_rel) * step_s
                        self.odom_edges.append((len(self.raw_trajectory) - 1, len(self.raw_trajectory), R_rel.T.copy(), t_step.copy()))
                        self.t = self.t + self.R @ t_step
                        self.R = self.R @ R_rel.T
                        self.raw_trajectory.append(self.t.copy())
                        self.trajectory.append(self.t.copy())
                        tracked = True
                        info["tracked"] = True

                        if parallax >= self.keyframe_min_px:
                            kf_id = len(self.raw_trajectory) - 1
                            P1 = self.K @ np.hstack([np.eye(3), np.zeros((3, 1))])
                            P2 = self.K @ np.hstack([R_rel, (t_rel * step_s).reshape(3, 1)])
                            X = cv2.triangulatePoints(P1, P2, p1[inl].T.astype(float), p2[inl].T.astype(float))
                            X = (X[:3] / np.where(np.abs(X[3:4]) < 1e-9, 1e-9, X[3:4])).T
                            ok = np.isfinite(X).all(axis=1) & (X[:, 2] > 0.1) & (X[:, 2] < 200.0)
                            if ok.any():
                                self.map_points.extend((self.R @ X[ok].T).T + self.t)

                            # Loop closure detection against older keyframes (best-overlapping revisit candidate)
                            best_loop = None
                            for j in range(max(0, len(self.kf_indices) - self.loop_min_gap)):
                                cand_des = self.kf_descriptors[j]
                                if cand_des is None or len(cand_des) < self.loop_min_inliers:
                                    continue
                                lm = self.matcher.match(cand_des, des)
                                if len(lm) < self.loop_min_inliers:
                                    continue
                                lp1 = np.float32([self.kf_keypoints[j][m.queryIdx].pt for m in lm])
                                lp2 = np.float32([kp[m.trainIdx].pt for m in lm])
                                disp_med = float(np.median(np.linalg.norm(lp2 - lp1, axis=1)))
                                if disp_med < 8.0:
                                    # Near-identical viewpoint revisit -> zero-translation loop closure anchor
                                    t_world = np.zeros(3, dtype=np.float64)
                                    best_loop = (j, len(lm), np.eye(3), t_world, disp_med)
                                    break
                                if disp_med < 35.0:
                                    try:
                                        R_loop, t_loop, linl = relative_pose_from_matches(lp1, lp2, self.K)
                                    except (RuntimeError, ValueError):
                                        continue
                                    if int(linl.sum()) >= self.loop_min_inliers:
                                        t_world = self.kf_rotations[j] @ ((-R_loop.T @ t_loop) * step_s)
                                        if best_loop is None or disp_med < best_loop[4]:
                                            best_loop = (j, int(linl.sum()), R_loop.T.copy(), t_world, disp_med)
                            if best_loop is not None:
                                j, n_linl, R_l, t_world, _ = best_loop
                                self.loop_edges.append((self.kf_indices[j], kf_id, R_l, t_world, n_linl))
                                info["loop_closed"] = True
                                info["loop_target_kf"] = self.kf_indices[j]

                            self.kf_indices.append(kf_id)
                            self.kf_keypoints.append(kp)
                            self.kf_descriptors.append(des)
                            self.kf_rotations.append(self.R.copy())
                            info["is_keyframe"] = True
                except (RuntimeError, ValueError):
                    pass

        if not tracked:
            self.tracking_losses += 1
            self.raw_trajectory.append(self.t.copy())
            self.trajectory.append(self.t.copy())
        self.prev = (kp, des)
        self.frame_idx += 1
        return info

    def optimize_pose_graph(self, loop_weight: float = 4.0) -> dict:
        """Refine trajectory positions using nonlinear least-squares over odometry + loop-closure constraints."""
        from scipy.optimize import least_squares
        n = len(self.raw_trajectory)
        if n < 3 or not self.loop_edges:
            return {"optimized": False, "n_poses": n, "n_loop_edges": len(self.loop_edges)}

        x0 = np.asarray(self.raw_trajectory, dtype=np.float64).ravel()

        def _residual(vec: np.ndarray) -> np.ndarray:
            P = vec.reshape(n, 3)
            res = [P[0] * 10.0]  # anchor origin
            # Odometry relative displacement residuals
            for k in range(1, n):
                delta_est = P[k] - P[k - 1]
                delta_obs = self.raw_trajectory[k] - self.raw_trajectory[k - 1]
                res.append(delta_est - delta_obs)
            # Loop-closure relative displacement residuals weighted strongly
            for i_kf, j_kf, _, t_l, _ in self.loop_edges:
                if 0 <= i_kf < n and 0 <= j_kf < n:
                    res.append(loop_weight * ((P[j_kf] - P[i_kf]) - t_l))
            return np.concatenate(res)

        sol = least_squares(_residual, x0, method="trf", max_nfev=200)
        opt_p = sol.x.reshape(n, 3)
        self.trajectory = [opt_p[k].copy() for k in range(n)]
        return {
            "optimized": True,
            "n_poses": n,
            "n_loop_edges": len(self.loop_edges),
            "cost_initial": float(0.5 * np.sum(_residual(x0) ** 2)),
            "cost_final": float(sol.cost),
        }
