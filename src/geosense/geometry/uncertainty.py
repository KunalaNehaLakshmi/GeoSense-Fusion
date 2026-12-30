from __future__ import annotations
import numpy as np


def propagate_linear(mean, cov, A, Q=None):
    """Push a Gaussian through x' = A x (+ process noise Q)."""
    A = np.asarray(A, float); cov = np.asarray(cov, float)
    out = A @ cov @ A.T
    if Q is not None:
        out = out + np.asarray(Q, float)
    return A @ np.asarray(mean, float), (out + out.T) / 2


def constant_velocity_model(dt, accel_std):
    """4-state [x,y,vx,vy] CV transition F and white-acceleration process noise Q."""
    F = np.eye(4); F[0, 2] = F[1, 3] = dt
    g = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
    return F, accel_std ** 2 * g @ g.T


def monte_carlo_corridor_probability(position_mean, position_cov, segment_start, segment_end, radius,
                                     samples=5000, seed=7):
    """P(2D Gaussian obstacle centre lies within `radius` of a 2D segment)."""
    mean = np.asarray(position_mean, float).reshape(2); cov = np.asarray(position_cov, float).reshape(2, 2)
    if np.min(np.linalg.eigvalsh(cov)) < -1e-9:
        raise ValueError("Covariance must be positive semidefinite")
    rng = np.random.default_rng(seed)
    pts = rng.multivariate_normal(mean, (cov + cov.T) / 2 + 1e-12 * np.eye(2), size=samples)
    a = np.asarray(segment_start, float); b = np.asarray(segment_end, float); ab = b - a
    t = np.clip(((pts - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
    return float(np.mean(np.linalg.norm(pts - (a + t[:, None] * ab), axis=1) < radius))
