"""Pinhole camera model in a ground-based world frame (x forward, y left, z up).
OpenCV camera axes: x right, y down, z forward.  X_cam = R_wc (X_world - C)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def intrinsics(fx, fy=None, cx=0.0, cy=0.0):
    return np.array([[fx, 0, cx], [0, fy or fx, cy], [0, 0, 1.0]])


@dataclass
class CameraModel:
    K: np.ndarray
    R_wc: np.ndarray
    C: np.ndarray
    image_size: tuple = (480, 270)      # (width, height)

    @classmethod
    def from_lookat(cls, position, yaw_deg, pitch_deg, K, image_size=(480, 270)):
        yaw, pit = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
        f = np.array([np.cos(pit) * np.cos(yaw), np.cos(pit) * np.sin(yaw), -np.sin(pit)])
        right = np.cross(f, [0, 0, 1.0]); right /= np.linalg.norm(right)
        down = np.cross(f, right)
        return cls(np.asarray(K, float), np.vstack([right, down, f]), np.asarray(position, float), image_size)

    def world_to_cam(self, X):
        return (self.R_wc @ (np.atleast_2d(X) - self.C).T).T

    def project(self, X):
        """-> (pixels Nx2, depth N). Points behind the camera get NaN pixels."""
        Xc = self.world_to_cam(X); z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = (self.K @ Xc.T).T; uv = uv[:, :2] / uv[:, 2:3]
        uv[z <= 1e-6] = np.nan
        return uv, z

    def pixel_to_ray(self, px):
        px = np.atleast_2d(px); d_cam = (np.linalg.inv(self.K) @ np.c_[px, np.ones(len(px))].T).T
        d = (self.R_wc.T @ d_cam.T).T
        return self.C, d / np.linalg.norm(d, axis=1, keepdims=True)

    def backproject_to_plane(self, px, plane_z=0.0):
        """Intersect pixel rays with the horizontal plane z = plane_z. NaN where the ray does not hit it."""
        C, d = self.pixel_to_ray(px)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (plane_z - C[2]) / d[:, 2]
        out = C + s[:, None] * d; out[(s <= 0) | ~np.isfinite(s)] = np.nan
        return out

    def ground_point_covariance(self, px, pixel_sigma=2.0, plane_z=0.0, eps=0.5):
        """Propagate isotropic pixel noise through the back-projection (numerical Jacobian) -> 2x2 cov (x,y)."""
        px = np.asarray(px, float); base = self.backproject_to_plane(px, plane_z)[0, :2]
        J = np.zeros((2, 2))
        for k in range(2):
            d = np.zeros(2); d[k] = eps
            J[:, k] = (self.backproject_to_plane(px + d, plane_z)[0, :2] - base) / eps
        return base, pixel_sigma ** 2 * J @ J.T


def estimate_pose_from_points(K, image_points, world_points, dist=None):
    """Camera pose from >=4 known world landmarks (e.g. surveyed ground markers) via PnP+RANSAC."""
    import cv2
    ok, rvec, tvec, inl = cv2.solvePnPRansac(np.asarray(world_points, np.float64), np.asarray(image_points, np.float64),
                                             np.asarray(K, np.float64), dist, reprojectionError=3.0, iterationsCount=200)
    if not ok:
        raise RuntimeError("PnP failed")
    R, _ = cv2.Rodrigues(rvec)
    return CameraModel(np.asarray(K, float), R, (-R.T @ tvec).ravel()), (None if inl is None else inl.ravel())
