"""Multi-sensor world-frame tracker (EKF, constant-velocity, ground plane).

Camera (via ground-plane back-projection of DeepSORT tracks), radar (range/azimuth/Doppler) and LiDAR
cluster centroids all update the SAME per-object state [x, y, vx, vy] with their own covariances.
Radar/LiDAR measurements that no camera-backed track explains spawn sensor-only tracks - this is what
keeps objects alive when the camera is degraded (fog, night) = the missing-modality behaviour.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
from .uncertainty import constant_velocity_model

CHI2_2DOF_99 = 9.21

CLASS_GEOMETRY = {   # (radius m, height m, process accel std m/s^2) - config-level prior per class
    "pedestrian": (0.30, 1.75, 1.2),
    "vehicle": (1.60, 1.55, 2.5),
    "truck": (2.20, 3.20, 2.0),
    "unknown": (0.60, 1.70, 2.0),
}


@dataclass
class WorldTrack:
    track_id: int
    x: np.ndarray
    P: np.ndarray
    cls: str = "unknown"
    cam_ids: set = field(default_factory=set)
    last_update: dict = field(default_factory=dict)   # source -> time
    hits: int = 0
    last_t: float = 0.0
    born_t: float = 0.0

    @property
    def geometry(self): return CLASS_GEOMETRY.get(self.cls, CLASS_GEOMETRY["unknown"])


class WorldTracker:
    GATE_FLOOR = 0.8   # metres; minimum association-gate term added to S = P + R. With calibrated (tight) covariances a 0 floor makes sensors fail to
                       # associate and spawn duplicates (1.96 tracks per true object vs 1.45 at 0.8, measured on the synthetic scenes)

    def __init__(self, gate=CHI2_2DOF_99, confirm_hits=2, max_coast_s=1.0, init_vel_std=3.0):
        self.gate, self.confirm_hits, self.max_coast_s, self.init_vel_std = gate, confirm_hits, max_coast_s, init_vel_std
        self.tracks: dict[int, WorldTrack] = {}; self.next_id = 1; self.cam_map: dict[int, int] = {}

    # ---- EKF primitives
    def _predict(self, tr, t):
        dt = t - tr.last_t
        if dt <= 0: return
        F, Q = constant_velocity_model(dt, tr.geometry[2])
        tr.x = F @ tr.x; tr.P = F @ tr.P @ F.T + Q; tr.last_t = t

    @staticmethod
    def _update_xy(tr, z, R, robust_thresh=CHI2_2DOF_99):
        """Position update with a Huber-style robust weight: a measurement whose normalised innovation squared exceeds
        `robust_thresh` has its covariance inflated by NIS/thresh, so gross outliers move the state far less."""
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1.0
        innov = np.asarray(z, float) - H @ tr.x; S = H @ tr.P @ H.T + R
        nis = float(innov @ np.linalg.solve(S, innov))
        if robust_thresh and nis > robust_thresh:
            R = R * (nis / robust_thresh); S = H @ tr.P @ H.T + R
        K = tr.P @ H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ innov
        I_KH = np.eye(4) - K @ H; tr.P = I_KH @ tr.P @ I_KH.T + K @ R @ K.T   # Joseph form

    @staticmethod
    def _update_doppler(tr, vr, sigma, sensor_xy):
        d = tr.x[:2] - np.asarray(sensor_xy, float); r = max(np.linalg.norm(d), 1e-6)
        u = d / r; h = float(u @ tr.x[2:])
        H = np.zeros((1, 4)); H[0, 2:] = u; H[0, :2] = (tr.x[2:] - u * h) / r      # d h / d [x y vx vy]
        S = (H @ tr.P @ H.T)[0, 0] + sigma ** 2; K = (tr.P @ H.T) / S
        tr.x = tr.x + (K * (vr - h)).ravel(); tr.P = (np.eye(4) - K @ H) @ tr.P

    def _maha(self, tr, z, R):
        S = tr.P[:2, :2] + R + (self.GATE_FLOOR ** 2) * np.eye(2); d = np.asarray(z, float) - tr.x[:2]
        return float(d @ np.linalg.solve(S, d))

    def _spawn(self, t, z, R, cls, source):
        P = np.diag([R[0, 0], R[1, 1], self.init_vel_std ** 2, self.init_vel_std ** 2]); P[:2, :2] = R
        tr = WorldTrack(self.next_id, np.array([z[0], z[1], 0.0, 0.0]), P, cls, last_t=t, born_t=t)
        tr.last_update[source] = t; tr.hits = 1; self.tracks[tr.track_id] = tr; self.next_id += 1
        return tr

    def _associate(self, tracks, meas):
        if not tracks or not meas: return [], list(range(len(meas)))
        C = np.full((len(tracks), len(meas)), 1e6)
        for i, tr in enumerate(tracks):
            for j, (z, R) in enumerate(meas):
                m = self._maha(tr, z, R)
                if m <= self.gate: C[i, j] = m
        rr, cc = linear_sum_assignment(C)
        pairs = [(i, j) for i, j in zip(rr, cc) if C[i, j] < 1e5]
        used = {j for _, j in pairs}
        return pairs, [j for j in range(len(meas)) if j not in used]

    # ---- main entry
    def step(self, t, camera=(), radar=(), lidar=()):
        """camera: [(cam_track_id, z_xy, R2x2, class_name)]
        radar : [(z_xy, R2x2, radial_velocity or None, sigma_vr, sensor_xy)]
        lidar : [(z_xy, R2x2, optional class_name)]"""
        for tr in self.tracks.values(): self._predict(tr, t)
        # camera: persistent DeepSORT id -> world track mapping first, gating for new ids
        pending = []
        for cid, z, R, cls in camera:
            wid = self.cam_map.get(cid)
            if wid in self.tracks and self._maha(self.tracks[wid], z, R) <= 4 * self.gate:
                tr = self.tracks[wid]; self._update_xy(tr, z, R); tr.last_update["camera"] = t; tr.hits += 1
                if cls != "unknown": tr.cls = cls
            else:
                pending.append((cid, z, R, cls))
        free = [tr for tr in self.tracks.values() if "camera" not in tr.last_update or tr.last_update["camera"] < t - 0.5 or tr.track_id not in self.cam_map.values()]
        pairs, new = self._associate(free, [(z, R) for _, z, R, _ in pending])
        for i, j in pairs:
            cid, z, R, cls = pending[j]; tr = free[i]
            self._update_xy(tr, z, R); tr.last_update["camera"] = t; tr.hits += 1; tr.cam_ids.add(cid); self.cam_map[cid] = tr.track_id
            if cls != "unknown": tr.cls = cls
        for j in new:
            cid, z, R, cls = pending[j]; tr = self._spawn(t, z, R, cls, "camera"); tr.cam_ids.add(cid); self.cam_map[cid] = tr.track_id
        # radar / lidar: update existing tracks, spawn sensor-only tracks for the rest
        alive = list(self.tracks.values())
        for source, meas_list in (("radar", radar), ("lidar", lidar)):
            ms = [(m[0], m[1]) for m in meas_list]
            pairs, new = self._associate(alive, ms)
            for i, j in pairs:
                tr = alive[i]; self._update_xy(tr, *ms[j]); tr.last_update[source] = t; tr.hits += 1
                if len(meas_list[j]) > 2 and source == "lidar" and tr.cls == "unknown": tr.cls = meas_list[j][2]
                if source == "radar" and meas_list[j][2] is not None:
                    self._update_doppler(tr, meas_list[j][2], meas_list[j][3], meas_list[j][4])
            for j in new:
                cls0 = meas_list[j][2] if (source == "lidar" and len(meas_list[j]) > 2) else "unknown"
                tr = self._spawn(t, *ms[j], cls0, source); alive.append(tr)
                if source == "radar" and meas_list[j][2] is not None:
                    self._update_doppler(tr, meas_list[j][2], meas_list[j][3], meas_list[j][4])
        for tid in [k for k, tr in self.tracks.items() if t - max(tr.last_update.values()) > self.max_coast_s]:
            del self.tracks[tid]
        return [tr for tr in self.tracks.values() if tr.hits >= self.confirm_hits]
