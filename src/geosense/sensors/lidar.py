"""3D & general LiDAR point cloud processing (Phase 4.2 upgrades).

Preserves existing `load_xyz`, `filter_points`, and `cluster_points` while adding:
- RANSAC ground-plane segmentation
- Statistical outlier removal & voxel grid downsampling
- 4-channel Bird's-Eye-View (BEV) voxel representation
- Object-level 3D bounding features (centroid, extent, orientation, density, height, range)
"""
from __future__ import annotations
import numpy as np


def load_xyz(path, columns: int, dtype=np.float32):
    """Load a raw binary point cloud (`columns` >= 3 must be given explicitly)."""
    if columns < 3:
        raise ValueError("columns must be >= 3")
    a = np.fromfile(path, dtype=dtype)
    if a.size % columns:
        raise ValueError(f"File length {a.size} is not divisible by columns={columns}")
    return a.reshape(-1, columns)


def filter_points(points, minimum=(-100, -100, -10), maximum=(100, 100, 20)):
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] < 3:
        raise ValueError("Expected Nx3+ point array")
    m = np.all((p[:, :3] >= minimum) & (p[:, :3] <= maximum), axis=1) & np.isfinite(p[:, :3]).all(axis=1)
    return p[m]


def remove_statistical_outliers(points: np.ndarray, k: int = 8, std_ratio: float = 2.0) -> np.ndarray:
    """Remove isolated sparse LiDAR noise via kNN mean distance threshold."""
    from scipy.spatial import cKDTree
    p = np.asarray(points, float)
    if len(p) <= k + 1:
        return p
    dists, _ = cKDTree(p[:, :3]).query(p[:, :3], k=k + 1)
    mean_d = dists[:, 1:].mean(axis=1)
    thresh = mean_d.mean() + std_ratio * max(mean_d.std(), 1e-6)
    return p[mean_d <= thresh]


def voxel_downsample(points: np.ndarray, voxel_size: float = 0.25) -> np.ndarray:
    """Deterministic spatial voxel-grid downsampling (one centroid/first representative per voxel)."""
    p = np.asarray(points, np.float32)
    if len(p) == 0:
        return p
    keys = np.floor(p[:, :3] / max(voxel_size, 1e-4)).astype(np.int64)
    # Shift to positive for fast 64-bit packing
    keys -= keys.min(axis=0, keepdims=True)
    packed = keys[:, 0] * 1_000_003 + keys[:, 1] * 1_000 + keys[:, 2]
    _, first_idx = np.unique(packed, return_index=True)
    return p[np.sort(first_idx)]


def segment_ground_ransac(
    points: np.ndarray,
    dist_thresh: float = 0.28,
    n_iters: int = 64,
    z_band: tuple[float, float] = (-3.5, 1.5),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment ground plane vs elevated obstacle points via RANSAC on lower-height band.

    Returns (non_ground_points, ground_points, plane_abcd).
    """
    p = np.asarray(points, float)
    if len(p) < 10:
        return p, p[:0], np.array([0.0, 0.0, 1.0, 0.0])
    cand_mask = (p[:, 2] >= z_band[0]) & (p[:, 2] <= z_band[1])
    cand = p[cand_mask, :3]
    if len(cand) < 10:
        cand = p[:, :3]

    rng = np.random.default_rng(seed)
    best_inliers = -1
    best_plane = np.array([0.0, 0.0, 1.0, 0.0])
    n_c = len(cand)
    for _ in range(n_iters):
        idx = rng.choice(n_c, size=3, replace=False)
        a, b, c = cand[idx[0]], cand[idx[1]], cand[idx[2]]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal = normal / norm
        # Ground plane must be predominantly horizontal (|nz| > 0.85)
        if abs(normal[2]) < 0.85:
            continue
        if normal[2] < 0:
            normal = -normal
        d = -float(np.dot(normal, a))
        err = np.abs(cand @ normal + d)
        cnt = int((err <= dist_thresh).sum())
        if cnt > best_inliers:
            best_inliers = cnt
            best_plane = np.array([normal[0], normal[1], normal[2], d])

    all_err = np.abs(p[:, :3] @ best_plane[:3] + best_plane[3])
    ground_mask = (all_err <= dist_thresh) & (p[:, 2] <= z_band[1])
    return p[~ground_mask], p[ground_mask], best_plane


def cluster_points(points, eps=0.8, min_points=5):
    """Euclidean clustering of non-ground points returning centroid, extent, orientation, and density."""
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    p_all = np.asarray(points, float)
    p = p_all[:, :3]
    if len(p) < min_points:
        return []
    pairs = cKDTree(p).query_pairs(eps, output_type="ndarray")
    n = len(p)
    if len(pairs) == 0:
        return []
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    out = []
    for k in np.unique(lab):
        q = p[lab == k]
        if len(q) >= min_points:
            cent = q.mean(axis=0)
            ext = q.max(axis=0) - q.min(axis=0)
            vol = float(max(ext[0], 0.1) * max(ext[1], 0.1) * max(ext[2], 0.1))
            # PCA yaw in XY plane
            yaw = 0.0
            if len(q) >= 3:
                xy = q[:, :2] - cent[:2]
                cov = (xy.T @ xy) / len(q)
                vals, vecs = np.linalg.eigh(cov)
                dom = vecs[:, np.argmax(vals)]
                yaw = float(np.arctan2(dom[1], dom[0]))
            out.append({
                "centroid": cent,
                "extent": ext,
                "n_points": int(len(q)),
                "density": float(len(q) / vol),
                "yaw_rad": yaw,
                "range_m": float(np.linalg.norm(cent[:2])),
            })
    out.sort(key=lambda c: c["range_m"])
    return out


def voxel_bev_tensor(
    points: np.ndarray,
    x_range: tuple[float, float] = (-40.0, 40.0),
    y_range: tuple[float, float] = (-40.0, 40.0),
    z_range: tuple[float, float] = (-2.0, 6.0),
    grid_size: int = 48,
) -> np.ndarray:
    """Convert Nx3+ point cloud to a 4-channel Bird's-Eye-View voxel tensor (4, H, W):
    ch0=log density, ch1=max height, ch2=mean height, ch3=mean intensity (or normalized range)."""
    p = np.asarray(points, np.float32)
    bev = np.zeros((4, grid_size, grid_size), dtype=np.float32)
    if len(p) == 0:
        return bev
    m = (
        (p[:, 0] >= x_range[0]) & (p[:, 0] < x_range[1]) &
        (p[:, 1] >= y_range[0]) & (p[:, 1] < y_range[1]) &
        (p[:, 2] >= z_range[0]) & (p[:, 2] < z_range[1])
    )
    q = p[m]
    if len(q) == 0:
        return bev
    gx = np.clip(((q[:, 0] - x_range[0]) / (x_range[1] - x_range[0]) * grid_size).astype(np.int32), 0, grid_size - 1)
    gy = np.clip(((q[:, 1] - y_range[0]) / (y_range[1] - y_range[0]) * grid_size).astype(np.int32), 0, grid_size - 1)
    flat_idx = gy * grid_size + gx
    cnt = np.bincount(flat_idx, minlength=grid_size * grid_size).astype(np.float32)
    z_norm = (q[:, 2] - z_range[0]) / (z_range[1] - z_range[0])
    z_sum = np.bincount(flat_idx, weights=z_norm, minlength=grid_size * grid_size).astype(np.float32)
    inten = np.clip(q[:, 3] / 100.0, 0.0, 1.0) if q.shape[1] >= 4 else np.linalg.norm(q[:, :2], axis=1) / 40.0
    i_sum = np.bincount(flat_idx, weights=inten, minlength=grid_size * grid_size).astype(np.float32)
    z_max = np.zeros(grid_size * grid_size, dtype=np.float32)
    np.maximum.at(z_max, flat_idx, z_norm)

    bev[0] = np.log1p(cnt).reshape(grid_size, grid_size) / 3.0
    bev[1] = z_max.reshape(grid_size, grid_size)
    bev[2] = (z_sum / np.maximum(cnt, 1.0)).reshape(grid_size, grid_size)
    bev[3] = (i_sum / np.maximum(cnt, 1.0)).reshape(grid_size, grid_size)
    return bev
