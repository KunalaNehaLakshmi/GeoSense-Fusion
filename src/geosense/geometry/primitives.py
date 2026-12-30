from __future__ import annotations
import numpy as np

def point_to_segment_distance(point, start, end):
    """Euclidean distance from a point to a finite line segment, in the same units."""
    p = np.asarray(point, dtype=float)
    a = np.asarray(start, dtype=float)
    b = np.asarray(end, dtype=float)
    if p.shape != a.shape or a.shape != b.shape:
        raise ValueError("point/start/end must have identical dimensionality")
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return float(np.linalg.norm(p-a))
    u = float(np.clip(np.dot(p-a, ab) / denom, 0.0, 1.0))
    closest = a + u * ab
    return float(np.linalg.norm(p-closest))

def transform_points_homography(points_xy, homography):
    pts = np.asarray(points_xy, dtype=float)
    H = np.asarray(homography, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or H.shape != (3, 3):
        raise ValueError("Expected points Nx2 and homography 3x3")
    homog = np.column_stack([pts, np.ones(len(pts))])
    mapped = (H @ homog.T).T
    denom = mapped[:, 2]
    if np.any(np.abs(denom) < 1e-12):
        raise ValueError("Homography maps one or more points to infinity")
    return mapped[:, :2] / denom[:, None]

def project_lidar_to_camera(points_lidar, lidar_to_camera, intrinsics):
    """Project Nx3 LiDAR points to pixels; matrices must come from real calibration."""
    xyz = np.asarray(points_lidar, dtype=float)
    T = np.asarray(lidar_to_camera, dtype=float)
    K = np.asarray(intrinsics, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("points_lidar must have shape Nx3")
    if T.shape != (4, 4) or K.shape != (3, 3):
        raise ValueError("Expected 4x4 extrinsics and 3x3 intrinsics")
    homogeneous = np.column_stack([xyz, np.ones(len(xyz))])
    cam = (T @ homogeneous.T).T[:, :3]
    valid = cam[:, 2] > 1e-6
    pixels_h = (K @ cam[valid].T).T
    pixels = pixels_h[:, :2] / pixels_h[:, 2:3]
    return pixels, valid
