"""Line-of-sight (LOS) geometry for mmWave blockage.

World frame: x forward (TX boresight), y left, z up, metres.  A moving object is modelled as a vertical
cylinder (radius, height).  It blocks the TX->RX segment if, at the horizontal point of closest approach,
the segment passes below the object's top and within radius + a Fresnel-zone margin.

Two different geometric objects are kept apart (v3 conflated them):
  * LOS corridor  : thin tube around the TX-RX segment  -> *blockage* test
  * beam sector   : true cone (apex at TX, half-angle)   -> *is the object inside the beam footprint*
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

C_LIGHT = 299_792_458.0


def fresnel_radius(d1, d2, frequency_hz=60e9):
    lam = C_LIGHT / frequency_hz
    d1 = np.asarray(d1, float); d2 = np.asarray(d2, float)
    return 0.5 * np.sqrt(lam * d1 * d2 / np.maximum(d1 + d2, 1e-9))


@dataclass(frozen=True)
class LOSLink:
    tx: tuple
    rx: tuple
    frequency_hz: float = 60e9
    fresnel_fraction: float = 0.6     # fraction of the first Fresnel zone that must be clear

    def segment(self):
        return np.asarray(self.tx, float), np.asarray(self.rx, float)

    def blocked_mask(self, xy, obj_radius, obj_height):
        """xy: (...,2) horizontal object-centre positions -> boolean array of the same leading shape."""
        a, b = self.segment()
        p = np.asarray(xy, float)
        ab = b[:2] - a[:2]; L2 = float(ab @ ab)
        if L2 < 1e-12:
            return np.zeros(p.shape[:-1], bool)
        u = np.clip(((p - a[:2]) @ ab) / L2, 0.0, 1.0)
        closest = a[:2] + u[..., None] * ab
        hdist = np.linalg.norm(p - closest, axis=-1)
        z_seg = a[2] + u * (b[2] - a[2])
        total = np.sqrt(L2 + (b[2] - a[2]) ** 2)
        margin = self.fresnel_fraction * fresnel_radius(u * total, (1 - u) * total, self.frequency_hz)
        return (hdist <= obj_radius + margin) & (z_seg <= obj_height + margin)

    def horizontal_distance(self, xy):
        a, b = self.segment(); p = np.asarray(xy, float); ab = b[:2] - a[:2]
        u = np.clip(((p - a[:2]) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        return np.linalg.norm(p - (a[:2] + u[..., None] * ab), axis=-1)


def point_in_cone(point, apex, axis, half_angle_rad):
    """True beam-footprint test: is `point` inside the cone with apex, unit axis, half-angle?"""
    v = np.asarray(point, float) - np.asarray(apex, float)
    ax = np.asarray(axis, float); ax = ax / np.linalg.norm(ax)
    n = np.linalg.norm(v, axis=-1)
    cosang = (v @ ax) / np.maximum(n, 1e-12)
    return (n > 0) & (cosang >= np.cos(half_angle_rad))


def first_crossing_time(position_xy, velocity_xy, link: LOSLink, obj_radius, obj_height, horizon=1.0, dt=0.01):
    """Earliest t in (0, horizon] where a constant-velocity object blocks the link (None if never).
    Sampled at dt and refined by linear interpolation of the clearance, so crossings between coarse
    horizons are not missed (v3 only looked at the end-point of each horizon)."""
    t = np.arange(0.0, horizon + dt / 2, dt)
    pts = np.asarray(position_xy, float)[None, :] + t[:, None] * np.asarray(velocity_xy, float)[None, :]
    mask = link.blocked_mask(pts, obj_radius, obj_height)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return None
    i = int(idx[0])
    return float(t[i]) if i == 0 else float(t[i - 1] + dt)  # first sampled instant that is blocked


def blockage_probability(mean, cov, link: LOSLink, obj_radius, obj_height, horizons=(0.1, 0.5, 1.0),
                         accel_std=1.0, samples=128, dt=0.05, seed=0):
    """Monte-Carlo P(blocked at some instant in (0, H]) for each horizon H.

    mean = [x, y, vx, vy]; cov 4x4 (tracker covariance).  Each sample also draws a constant
    acceleration ~ N(0, accel_std^2) so the prediction uncertainty grows with lead time.
    Returns dict: {'prob': {H: p}, 'mean_time_to_block': float or None, 'p_any': p(H_max)}.
    """
    mean = np.asarray(mean, float); cov = np.asarray(cov, float)
    if mean.shape != (4,) or cov.shape != (4, 4):
        raise ValueError("mean must be (4,) [x,y,vx,vy]; cov must be (4,4)")
    rng = np.random.default_rng(seed)
    cov = (cov + cov.T) / 2 + 1e-9 * np.eye(4)
    s = rng.multivariate_normal(mean, cov, size=samples)
    acc = rng.normal(0.0, accel_std, size=(samples, 2))
    hmax = max(horizons)
    t = np.arange(dt, hmax + dt / 2, dt)
    pos = s[:, None, :2] + s[:, None, 2:] * t[None, :, None] + 0.5 * acc[:, None, :] * t[None, :, None] ** 2
    blocked = link.blocked_mask(pos, obj_radius, obj_height)          # (S, T)
    probs = {float(h): float(np.mean(blocked[:, t <= h + 1e-9].any(axis=1))) for h in horizons}
    first = np.where(blocked.any(axis=1), t[np.argmax(blocked, axis=1)], np.nan)
    mt = float(np.nanmean(first)) if np.isfinite(first).any() else None
    return {"prob": probs, "mean_time_to_block": mt, "p_any": probs[float(hmax)]}
