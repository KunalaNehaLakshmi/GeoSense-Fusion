"""Phase 4.1: Complete 2D polar LiDAR processing (DeepSense Scenarios 8, 9, 24-29).

Converts polar [range_m, angle_rad] scans (raw 460-ray & SCR moving-object 216-ray) into:
- Cartesian point sets & filtered occupancy grids
- 64-bin polar angular range-profile & SCR occupancy vectors (for Polar 1D-CNN)
- 2-channel 2D Cartesian Bird's-Eye-View maps (for 2D Range-Image/BEV CNN)
- Tracked closest-object dynamics & sector intersection features
"""
from __future__ import annotations
import numpy as np
from .lidar import cluster_points


def polar_to_cartesian(pts_polar: np.ndarray, r_min: float = 0.1, r_max: float = 60.0) -> np.ndarray:
    """Convert valid (N, 2) [range_m, angle_rad] points to filtered (M, 3) [x, y, 0]."""
    if pts_polar is None or pts_polar.ndim != 2 or pts_polar.shape[1] < 2:
        return np.empty((0, 3), dtype=np.float32)
    r = pts_polar[:, 0].astype(np.float32)
    a = pts_polar[:, 1].astype(np.float32)
    m = np.isfinite(r) & np.isfinite(a) & (r >= r_min) & (r <= r_max)
    if not m.any():
        return np.empty((0, 3), dtype=np.float32)
    rv, av = r[m], a[m]
    return np.column_stack([rv * np.cos(av), rv * np.sin(av), np.zeros_like(rv)]).astype(np.float32)


def polar_profile_64(raw_pts: np.ndarray | None, scr_pts: np.ndarray | None, n_bins: int = 32, r_max: float = 40.0) -> np.ndarray:
    """Return (2, n_bins) normalized polar profile [min_range_raw_inv, scr_moving_density] across [-pi, pi]."""
    prof = np.zeros((2, n_bins), dtype=np.float32)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    if raw_pts is not None and raw_pts.ndim == 2 and raw_pts.shape[1] >= 2:
        r, a = raw_pts[:, 0], raw_pts[:, 1]
        m = np.isfinite(r) & np.isfinite(a) & (r >= 0.1) & (r <= r_max)
        if m.any():
            b = np.clip(np.digitize(np.arctan2(np.sin(a[m]), np.cos(a[m])), edges) - 1, 0, n_bins - 1)
            for k in range(n_bins):
                rk = r[m][b == k]
                if len(rk):
                    # Inverse proximity: 1.0 near sensor, 0.0 far
                    prof[0, k] = float(np.clip(1.0 - np.min(rk) / r_max, 0.0, 1.0))
    if scr_pts is not None and scr_pts.ndim == 2 and scr_pts.shape[1] >= 2:
        r, a = scr_pts[:, 0], scr_pts[:, 1]
        m = np.isfinite(r) & np.isfinite(a) & (r >= 0.1) & (r <= r_max)
        if m.any():
            b = np.clip(np.digitize(np.arctan2(np.sin(a[m]), np.cos(a[m])), edges) - 1, 0, n_bins - 1)
            cnt = np.bincount(b, minlength=n_bins).astype(np.float32)
            prof[1] = np.clip(cnt / 8.0, 0.0, 1.0)
    return prof


def lidar2d_bev_grid(raw_pts: np.ndarray | None, scr_pts: np.ndarray | None, grid_size: int = 32, span_m: float = 25.0) -> np.ndarray:
    """Convert raw + SCR 2D polar LiDAR scans to a 2-channel BEV grid (2, G, G)."""
    grid = np.zeros((2, grid_size, grid_size), dtype=np.float32)
    for ch, pts in ((0, raw_pts), (1, scr_pts)):
        xy = polar_to_cartesian(pts, r_min=0.1, r_max=span_m * 1.4)
        if len(xy) == 0:
            continue
        m = (np.abs(xy[:, 0]) < span_m) & (np.abs(xy[:, 1]) < span_m)
        xy = xy[m]
        if len(xy) == 0:
            continue
        gx = np.clip(((xy[:, 0] + span_m) / (2.0 * span_m) * grid_size).astype(np.int32), 0, grid_size - 1)
        gy = np.clip(((xy[:, 1] + span_m) / (2.0 * span_m) * grid_size).astype(np.int32), 0, grid_size - 1)
        cnt = np.bincount(gy * grid_size + gx, minlength=grid_size * grid_size).astype(np.float32)
        grid[ch] = np.clip(np.log1p(cnt).reshape(grid_size, grid_size) / 2.5, 0.0, 1.0)
    return grid


def sample_lidar2d_points(raw_pts: np.ndarray | None, scr_pts: np.ndarray | None, max_points: int = 128) -> np.ndarray:
    """Return fixed-size (max_points, 4) point set [x_norm, y_norm, r_norm, is_scr]."""
    pts_list = []
    if scr_pts is not None:
        xy_s = polar_to_cartesian(scr_pts)
        if len(xy_s):
            r = np.linalg.norm(xy_s[:, :2], axis=1) / 40.0
            pts_list.append(np.column_stack([xy_s[:, 0] / 40.0, xy_s[:, 1] / 40.0, r, np.ones(len(xy_s), dtype=np.float32)]))
    if raw_pts is not None:
        xy_r = polar_to_cartesian(raw_pts)
        if len(xy_r):
            r = np.linalg.norm(xy_r[:, :2], axis=1) / 40.0
            pts_list.append(np.column_stack([xy_r[:, 0] / 40.0, xy_r[:, 1] / 40.0, r, np.zeros(len(xy_r), dtype=np.float32)]))
    out = np.zeros((max_points, 4), dtype=np.float32)
    if not pts_list:
        return out
    cat = np.vstack(pts_list)
    if len(cat) > max_points:
        step = max(len(cat) // max_points, 1)
        cat = cat[::step][:max_points]
    out[: len(cat)] = np.clip(cat, -2.0, 2.0)
    return out
