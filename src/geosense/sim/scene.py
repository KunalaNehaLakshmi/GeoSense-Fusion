"""Physically-motivated synthetic mmWave scene for developing and validating the full pipeline.

NOT DeepSense6G and NOT evidence about real-world accuracy.  Purpose: every module (rendering -> pixel
segmentation -> DeepSORT -> ground-plane geometry -> multi-sensor EKF -> LOS probability -> learned
fusion -> handoff outage) can be run, unit-tested and ablated against EXACT ground truth.

World: x forward from the TX (boresight), y left, z up (m). TX mast at (0,0,tx_z). A user equipment (UE)
moves along y at x~ue_x. Pedestrians cross; vehicles/trucks drive along +-y. Ground-truth blockage = an
actor's footprint intersects the TX-UE segment below its height (oriented-box test, distinct from the
cylinder model the predictor uses, so there is genuine model mismatch).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from ..geometry.camera_model import CameraModel, intrinsics
from ..geometry.los import LOSLink, fresnel_radius

# kind: (half_length_along_motion, half_width, height, speed_range, draw_colour_base)
KINDS = {
    "pedestrian": (0.30, 0.30, 1.75, (1.0, 1.9)),
    "vehicle": (2.20, 0.90, 1.50, (4.0, 10.0)),
    "truck": (4.00, 1.25, 3.20, (3.5, 8.0)),
}
IMG_W, IMG_H = 480, 270
K_DEFAULT = intrinsics(300.0, cx=IMG_W / 2, cy=IMG_H / 2)


def camera_A():
    return CameraModel.from_lookat([0.0, 0.0, 2.4], yaw_deg=0.0, pitch_deg=6.0, K=K_DEFAULT, image_size=(IMG_W, IMG_H))


def camera_B():   # different mounting: shifted, higher, yawed, steeper pitch, different focal length
    return CameraModel.from_lookat([-0.6, 1.4, 3.4], yaw_deg=-6.0, pitch_deg=11.0,
                                   K=intrinsics(260.0, cx=IMG_W / 2, cy=IMG_H / 2), image_size=(IMG_W, IMG_H))


CAMERA_POSES = {   # name: (position, yaw_deg, pitch_deg, focal_px).  A, C, D are TRAIN mountings; B and E are held out.
    "A": ((0.0, 0.0, 2.4), 0.0, 6.0, 300.0), "B": ((-0.6, 1.4, 3.4), -6.0, 11.0, 260.0),
    "C": ((0.3, -1.0, 3.0), 5.0, 8.0, 320.0), "D": ((-0.3, 0.8, 2.0), -3.0, 4.0, 280.0),
    "E": ((0.5, 0.5, 4.0), 8.0, 14.0, 240.0),
    "F": ((0.2, 0.3, 3.6), 2.0, 12.0, 270.0), "G": ((-0.4, -0.6, 2.6), -4.0, 7.0, 310.0),   # F, G only used to fit the class model / calibration
}


def camera_by_name(name):
    pos, yaw, pitch, f = CAMERA_POSES[name]
    return CameraModel.from_lookat(list(pos), yaw_deg=yaw, pitch_deg=pitch, K=intrinsics(f, cx=IMG_W / 2, cy=IMG_H / 2), image_size=(IMG_W, IMG_H))


@dataclass
class Actor:
    kind: str; t0: float; x: float; y0: float; vy: float; color: tuple
    @property
    def L(self): return KINDS[self.kind][0]
    @property
    def W(self): return KINDS[self.kind][1]
    @property
    def H(self): return KINDS[self.kind][2]
    def active(self, t, y_lim=11.0):
        y = self.y0 + self.vy * (t - self.t0)
        return (t >= self.t0) & (np.abs(y) <= y_lim)
    def pos(self, t): return np.array([self.x, self.y0 + self.vy * (t - self.t0)])
    def vel(self): return np.array([0.0, self.vy])
    def corners(self, t):
        c = self.pos(t); L, W, H = self.L, self.W, self.H
        xs = c[0] + np.array([-W, W]); ys = c[1] + np.array([-L, L]); zs = np.array([0.0, H])
        return np.array([[x, y, z] for x in xs for y in ys for z in zs])


@dataclass
class SceneConfig:
    fps: float = 10.0
    duration_s: float = 40.0
    tx: tuple = (0.0, 0.0, 2.0)
    ue_x: float = 30.0
    ue_z: float = 1.2
    n_ped: int = 7
    n_vehicle: int = 5
    n_truck: int = 1
    quiet_start_s: float = 3.5          # actor-free lead-in (background-model warm-up)
    gps_rate_hz: float = 5.0
    gps_sigma: float = 0.35
    power_noise_db: float = 1.0
    weather: float = 0.0                # 0 clear .. 1 heavy fog/rain/night


def _palette(rng):
    h = rng.uniform(0, 180); s = rng.uniform(120, 255); v = rng.uniform(140, 255)
    import cv2
    bgr = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(c) for c in bgr)


def build_scene(seed: int, cfg: SceneConfig):
    rng = np.random.default_rng(seed)
    actors = []
    span = cfg.duration_s - cfg.quiet_start_s - 6.0
    for kind, n in (("pedestrian", cfg.n_ped), ("vehicle", cfg.n_vehicle), ("truck", cfg.n_truck)):
        for _ in range(n):
            sp = rng.uniform(*KINDS[kind][3]); direction = rng.choice([-1, 1])
            x = rng.uniform(7.0, 27.0) if kind == "pedestrian" else rng.choice([9.0, 13.0, 17.0, 21.0, 25.0]) + rng.uniform(-1, 1)
            t0 = cfg.quiet_start_s + rng.uniform(0, span)
            actors.append(Actor(kind, t0, float(x), float(-direction * 10.5), float(direction * sp), _palette(rng)))
    # UE moves along y, reflecting inside +-7 m
    n = int(cfg.fps * cfg.duration_s)
    t = np.arange(n) / cfg.fps
    y = rng.uniform(-4, 4); v = rng.choice([-1, 1]) * rng.uniform(0.8, 2.5); ue_y = np.zeros(n)
    for k in range(n):
        y += v / cfg.fps
        if abs(y) > 7: v = -v; y = np.clip(y, -7, 7)
        ue_y[k] = y
    return {"seed": seed, "cfg": cfg, "actors": actors, "t": t, "ue_xy": np.c_[np.full(n, cfg.ue_x), ue_y]}


def knife_edge_loss_db(v):
    """ITU-R P.526 single knife-edge approximation: J(v) = 6.9 + 20 log10( sqrt((v-0.1)^2 + 1) + v - 0.1 ), 0 for v <= -0.78."""
    v = np.asarray(v, float)
    return np.where(v > -0.78, 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1), 0.0)


def true_blocked(scene):
    """Oriented-footprint blockage ground truth + knife-edge diffraction loss for the received-power stream.
    Penetration h = -min over the TX-UE segment of the signed distance to each actor's 3D box; v = h*sqrt(2D/(lam d1 d2));
    the 60 GHz Fresnel radius is only ~9 cm at 25 m, so power collapses over ~0.25 s for a walking pedestrian."""
    cfg = scene["cfg"]; t = scene["t"]; n = len(t); tx = np.asarray(cfg.tx)
    blocked = np.zeros(n, bool); loss_db = np.zeros(n); s = np.linspace(0, 1, 160); lam = 299_792_458.0 / 60e9
    for k in range(n):
        rx = np.array([*scene["ue_xy"][k], cfg.ue_z]); seg = tx + s[:, None] * (rx - tx)
        total = np.linalg.norm(rx - tx); lam_m = fresnel_radius(s * total, (1 - s) * total)
        for a in scene["actors"]:
            if not a.active(t[k]): continue
            c = a.pos(t[k]); dx = np.abs(seg[:, 0] - c[0]); dy = np.abs(seg[:, 1] - c[1]); dz = seg[:, 2] - a.H
            if ((dx <= a.W + 0.5 * lam_m) & (dy <= a.L + 0.5 * lam_m) & (dz <= 0)).any(): blocked[k] = True
            sd = np.maximum(np.maximum(dx - a.W, dy - a.L), dz)             # signed distance to the box (<0 inside)
            i = int(np.argmin(sd)); h = -sd[i]
            d1 = max(s[i] * total, 0.5); d2 = max((1 - s[i]) * total, 0.5)
            loss_db[k] += float(knife_edge_loss_db(h * np.sqrt(2 * total / (lam * d1 * d2))))
    return blocked, np.minimum(loss_db, 40.0)


def rx_power(scene, loss_db, rng):
    cfg = scene["cfg"]; d = np.linalg.norm(np.c_[scene["ue_xy"], np.full(len(loss_db), cfg.ue_z)] - np.asarray(cfg.tx), axis=1)
    return -60.0 - 20 * np.log10(d / 10.0) - loss_db + rng.normal(0, cfg.power_noise_db, len(d))


def gps_stream(scene, rng):
    cfg = scene["cfg"]; t = scene["t"]; step = max(1, int(round(cfg.fps / cfg.gps_rate_hz)))
    idx = np.arange(0, len(t), step)
    return {"t": t[idx], "x": scene["ue_xy"][idx, 0] + rng.normal(0, cfg.gps_sigma, len(idx)),
            "y": scene["ue_xy"][idx, 1] + rng.normal(0, cfg.gps_sigma, len(idx))}


# ---------------- sensors ----------------
def radar_frame(scene, k, rng, weather=0.0, tx_xy=(0.0, 0.0)):
    """List of dicts: range, azimuth, radial_velocity (+ false alarms). Radar is weather-insensitive (rain: slightly lower Pd)."""
    t = scene["t"][k]; out = []
    for a in scene["actors"]:
        if not a.active(t): continue
        p = a.pos(t) - tx_xy; r = np.linalg.norm(p)
        pd = (0.80 if a.kind == "pedestrian" else 0.95) * (1 - 0.15 * weather)
        if r < 55 and rng.random() < pd:
            out.append({"range": r + rng.normal(0, 0.15), "azimuth": np.arctan2(p[1], p[0]) + rng.normal(0, np.deg2rad(0.8)),
                        "radial_velocity": float(p @ a.vel() / r) + rng.normal(0, 0.12)})
    for _ in range(rng.poisson(0.25)):
        r = rng.uniform(8, 40); az = rng.uniform(-0.6, 0.6)
        out.append({"range": r, "azimuth": az, "radial_velocity": rng.normal(0, 1.5)})
    return out


def lidar_points(scene, k, rng, weather=0.0, tx_xy=(0.0, 0.0)):
    """Raw Nx3 point cloud (ground removed): points on actor surfaces, density ~1/d^2, fog thins far returns."""
    t = scene["t"][k]; pts = []
    for a in scene["actors"]:
        if not a.active(t): continue
        c = a.pos(t); d = np.linalg.norm(c - tx_xy)
        if d > 45 * (1 - 0.45 * weather): continue
        n = int(np.clip(260 * (10.0 / d) ** 2, 8, 400) * (a.L * a.W) ** 0.25)
        # a real LiDAR only sees the surface facing it: restrict to the near ~40% of the depth extent (centroid bias!)
        px = c[0] - a.W + rng.uniform(0, 0.8 * a.W, n); py = c[1] + rng.uniform(-a.L, a.L, n); pz = rng.uniform(0.2, a.H, n)
        pts.append(np.c_[px, py, pz] + rng.normal(0, 0.03, (n, 3)))
    for _ in range(rng.poisson(0.6)):      # sparse clutter
        pts.append(np.c_[rng.uniform(5, 40), rng.uniform(-10, 10), rng.uniform(0.3, 1.5)] + rng.normal(0, .05, (3, 3)))
    return np.vstack(pts) if pts else np.empty((0, 3))


def render_frame(scene, k, cam: CameraModel, background, rng):
    """Clean (weather-free) BGR frame: static textured background + shaded actor boxes."""
    import cv2
    img = background.copy(); t = scene["t"][k]
    order = sorted([a for a in scene["actors"] if a.active(t)], key=lambda a: -np.linalg.norm(a.pos(t)))   # far -> near
    for a in order:
        uv, z = cam.project(a.corners(t))
        if np.isnan(uv).any(): continue
        hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(img, hull, a.color)
        x, y, w, h = cv2.boundingRect(hull)                    # simple shading so blobs are not flat
        y0, y1, x0, x1 = max(0, y), min(IMG_H, y + h), max(0, x), min(IMG_W, x + w)
        sl = img[y0:y1, x0:x1]
        if sl.size:
            img[y0:y1, x0:x1] = np.clip(sl.astype(np.int16) + rng.integers(-6, 7, sl.shape[:2] + (1,)), 0, 255).astype(np.uint8)
    return img


def make_background(seed, size=(IMG_W, IMG_H)):
    import cv2
    rng = np.random.default_rng(10_000 + seed); w, h = size
    base = rng.integers(60, 120, (h // 8, w // 8, 3), dtype=np.uint8)
    bg = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    grad = np.linspace(40, -20, h)[:, None, None]
    return np.clip(bg.astype(np.float32) + grad, 0, 255).astype(np.uint8)
