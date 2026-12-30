"""DeepSORT-style multi-object tracker (Wojke et al. 2017) implemented from scratch.

Components: 8-state Kalman filter (cx, cy, aspect, height + velocities), Mahalanobis gating (chi-square
9.4877 @ 95%, 4 dof), a matching cascade by track age, IoU re-association for tentative / just-lost tracks,
optional appearance embeddings (cosine gallery). Without a ReID model supply no embeddings and the
tracker is motion+IoU only (the code path is still the DeepSORT cascade, but you lose appearance cues).
State is JSON-serialisable so tracking can resume at chunk boundaries (see ResumableTrackingSequence).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
from .detector import Detection

CHI2_4DOF_95 = 9.4877


def iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1)); iy = max(0.0, min(ay2, by2) - max(ay1, by1)); inter = ix * iy
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1); ub = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(ua + ub - inter, 1e-9)


def xyxy_to_xyah(b):
    x1, y1, x2, y2 = b; w = x2 - x1; h = max(y2 - y1, 1e-6)
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h], float)


def xyah_to_xyxy(m):
    cx, cy, a, h = m[:4]; w = a * h
    return (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))


class KalmanBoxFilter:
    """Constant-velocity Kalman filter on (cx, cy, a, h); noise scaled by box height as in DeepSORT."""
    def __init__(self, std_pos=1 / 20, std_vel=1 / 160):
        self.std_pos, self.std_vel = std_pos, std_vel
        self.F = np.eye(8); self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]; h = z[3]
        std = [2 * self.std_pos * h, 2 * self.std_pos * h, 1e-2, 2 * self.std_pos * h,
               10 * self.std_vel * h, 10 * self.std_vel * h, 1e-5, 10 * self.std_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        q = np.diag(np.square([self.std_pos * h, self.std_pos * h, 1e-2, self.std_pos * h,
                               self.std_vel * h, self.std_vel * h, 1e-5, self.std_vel * h]))
        return self.F @ mean, self.F @ cov @ self.F.T + q

    def project(self, mean, cov):
        h = mean[3]
        r = np.diag(np.square([self.std_pos * h, self.std_pos * h, 1e-1, self.std_pos * h]))
        return self.H @ mean, self.H @ cov @ self.H.T + r

    def update(self, mean, cov, z):
        pm, S = self.project(mean, cov)
        K = np.linalg.solve(S, self.H @ cov.T).T          # cov H^T S^-1
        return mean + K @ (z - pm), cov - K @ S @ K.T

    def gating_distance(self, mean, cov, measurements):
        pm, S = self.project(mean, cov)
        d = measurements - pm
        L = np.linalg.cholesky(S)
        y = np.linalg.solve(L, d.T)
        return np.sum(y * y, axis=0)


TENTATIVE, CONFIRMED, DELETED = 1, 2, 3


@dataclass
class Track:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    class_id: int = 0
    confidence: float = 0.0
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    state: int = TENTATIVE
    gallery: list = field(default_factory=list)
    n_init: int = 3
    max_age: int = 30

    @property
    def box(self): return xyah_to_xyxy(self.mean)
    @property
    def missed(self): return self.time_since_update
    def is_confirmed(self): return self.state == CONFIRMED

    def to_dict(self):
        return {"track_id": self.track_id, "mean": self.mean.tolist(), "cov": self.cov.tolist(),
                "class_id": self.class_id, "confidence": self.confidence, "hits": self.hits, "age": self.age,
                "time_since_update": self.time_since_update, "state": self.state,
                "gallery": [g.tolist() for g in self.gallery], "n_init": self.n_init, "max_age": self.max_age}

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["mean"] = np.asarray(d["mean"], float); d["cov"] = np.asarray(d["cov"], float)
        d["gallery"] = [np.asarray(g, float) for g in d.get("gallery", [])]
        return cls(**d)


class DeepSORTTracker:
    def __init__(self, max_age=30, min_hits=3, iou_gate=0.1, appearance_weight=0.5,
                 max_cost=0.75, gallery_size=50, gate_threshold=CHI2_4DOF_95):
        self.max_age, self.n_init = max_age, min_hits
        self.min_iou, self.w_app, self.max_cost = iou_gate, appearance_weight, max_cost
        self.gallery_size, self.gate = gallery_size, gate_threshold
        self.kf = KalmanBoxFilter(); self.tracks: list[Track] = []; self.next_id = 1

    # ---- cost / matching helpers
    def _cost(self, tracks, dets, use_appearance=True):
        C = np.full((len(tracks), len(dets)), 1e5)
        if not tracks or not dets: return C
        meas = np.array([xyxy_to_xyah(d.xyxy) for d in dets])
        for i, t in enumerate(tracks):
            maha = self.kf.gating_distance(t.mean, t.cov, meas)
            for j, d in enumerate(dets):
                if maha[j] > self.gate: continue
                c = 1.0 - iou(t.box, d.xyxy)
                if use_appearance and d.embedding is not None and t.gallery:
                    g = np.array(t.gallery); e = np.asarray(d.embedding, float)
                    cos = 1.0 - (g @ e) / (np.linalg.norm(g, axis=1) * np.linalg.norm(e) + 1e-9)
                    c = (1 - self.w_app) * c + self.w_app * float(cos.min())
                C[i, j] = c
        return C

    def _assign(self, tracks, dets, t_idx, d_idx, use_appearance=True):
        if not t_idx or not d_idx: return [], list(t_idx), list(d_idx)
        C = self._cost([tracks[i] for i in t_idx], [dets[j] for j in d_idx], use_appearance)
        C[C > self.max_cost] = self.max_cost + 1e-5
        rr, cc = linear_sum_assignment(C)
        matches, ut, ud = [], set(range(len(t_idx))), set(range(len(d_idx)))
        for r, c in zip(rr, cc):
            if C[r, c] <= self.max_cost:
                matches.append((t_idx[r], d_idx[c])); ut.discard(r); ud.discard(c)
        return matches, [t_idx[r] for r in sorted(ut)], [d_idx[c] for c in sorted(ud)]

    def update(self, detections, coasting=False):
        dets = list(detections)
        for t in self.tracks:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov); t.age += 1; t.time_since_update += 1
        conf_idx = [i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconf_idx = [i for i, t in enumerate(self.tracks) if not t.is_confirmed()]
        unmatched_d = list(range(len(dets))); matches = []
        # matching cascade over track age (confirmed tracks)
        for level in range(self.max_age):
            if not unmatched_d: break
            ids = [i for i in conf_idx if self.tracks[i].time_since_update == 1 + level]
            if not ids: continue
            m, _, unmatched_d = self._assign(self.tracks, dets, ids, unmatched_d)
            matches += m
        matched_t = {i for i, _ in matches}
        # IoU association for tentative + just-lost confirmed tracks
        iou_idx = unconf_idx + [i for i in conf_idx if i not in matched_t and self.tracks[i].time_since_update == 1]
        m, _, unmatched_d = self._assign(self.tracks, dets, iou_idx, unmatched_d, use_appearance=False)
        matches += m
        for ti, dj in matches:
            t, d = self.tracks[ti], dets[dj]
            t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xyah(d.xyxy))
            t.hits += 1; t.time_since_update = 0; t.class_id = d.class_id; t.confidence = d.confidence
            if d.embedding is not None:
                t.gallery = (t.gallery + [np.asarray(d.embedding, float)])[-self.gallery_size:]
            if t.state == TENTATIVE and t.hits >= self.n_init: t.state = CONFIRMED
        matched_t = {i for i, _ in matches}
        for i, t in enumerate(self.tracks):
            if i in matched_t: continue
            if t.state == TENTATIVE or t.time_since_update > self.max_age: t.state = DELETED
        for j in unmatched_d:
            d = dets[j]; mean, cov = self.kf.initiate(xyxy_to_xyah(d.xyxy))
            t = Track(self.next_id, mean, cov, d.class_id, d.confidence, n_init=self.n_init, max_age=self.max_age)
            if d.embedding is not None: t.gallery = [np.asarray(d.embedding, float)]
            if self.n_init <= 1: t.state = CONFIRMED
            self.tracks.append(t); self.next_id += 1
        self.tracks = [t for t in self.tracks if t.state != DELETED]
        return [t for t in self.tracks if t.is_confirmed() and (coasting or t.time_since_update == 0)]

    def state_dict(self):
        return {"next_id": self.next_id, "tracks": [t.to_dict() for t in self.tracks]}

    def load_state_dict(self, state):
        self.next_id = int(state["next_id"]); self.tracks = [Track.from_dict(r) for r in state["tracks"]]
