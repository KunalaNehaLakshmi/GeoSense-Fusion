"""Phase 3: ByteTrack-style two-stage multi-object tracker with track age, velocity, acceleration, and occlusion state."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
from .detector import Detection
from .tracking import KalmanBoxFilter, iou, xyxy_to_xyah, xyah_to_xyxy


@dataclass
class ByteTrack:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    class_id: int = 0
    confidence: float = 0.0
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    activated: bool = False
    prev_v: tuple[float, float] = (0.0, 0.0)
    accel: tuple[float, float] = (0.0, 0.0)
    prev_area: float = 0.0
    area_rate: float = 0.0

    @property
    def box(self):
        return xyah_to_xyxy(self.mean)


class ByteTracker:
    """Two-stage MOT (high-conf matching first, low-conf IoU rescue for occluded objects)."""

    def __init__(self, high_thresh: float = 0.35, low_thresh: float = 0.10, match_iou: float = 0.25, max_age: int = 20, min_hits: int = 2):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou = match_iou
        self.max_age = max_age
        self.min_hits = min_hits
        self.kf = KalmanBoxFilter()
        self.tracks: list[ByteTrack] = []
        self.next_id = 1

    def _iou_match(self, trks: list[ByteTrack], dets: list[Detection], min_iou: float):
        if not trks or not dets:
            return [], list(range(len(trks))), list(range(len(dets)))
        cost = np.ones((len(trks), len(dets)), dtype=np.float64)
        for i, t in enumerate(trks):
            for j, d in enumerate(dets):
                cost[i, j] = 1.0 - iou(t.box, d.xyxy)
        rr, cc = linear_sum_assignment(cost)
        matches, ut, ud = [], set(range(len(trks))), set(range(len(dets)))
        for r, c in zip(rr, cc):
            if 1.0 - cost[r, c] >= min_iou:
                matches.append((r, c))
                ut.discard(r)
                ud.discard(c)
        return matches, sorted(ut), sorted(ud)

    def _update_track(self, t: ByteTrack, d: Detection):
        prev_cx, prev_cy = t.mean[0], t.mean[1]
        z = xyxy_to_xyah(d.xyxy)
        t.mean, t.cov = self.kf.update(t.mean, t.cov, z)
        vx = float(t.mean[0] - prev_cx)
        vy = float(t.mean[1] - prev_cy)
        ax = vx - t.prev_v[0]
        ay = vy - t.prev_v[1]
        t.prev_v = (vx, vy)
        t.accel = (ax, ay)
        area = max(0.0, (d.xyxy[2] - d.xyxy[0]) * (d.xyxy[3] - d.xyxy[1]))
        t.area_rate = area - t.prev_area
        t.prev_area = area
        t.confidence = d.confidence
        t.class_id = d.class_id
        t.hits += 1
        t.time_since_update = 0
        if t.hits >= self.min_hits:
            t.activated = True

    def update(self, detections: list[Detection]) -> tuple[list[ByteTrack], int]:
        """Advance tracker by 1 frame. Returns (confirmed_or_active_tracks, lost_count)."""
        for t in self.tracks:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)
            t.age += 1
            t.time_since_update += 1

        hi_dets = [d for d in detections if d.confidence >= self.high_thresh]
        lo_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        active = [t for t in self.tracks if t.activated]
        unconf = [t for t in self.tracks if not t.activated]

        # Stage 1: match active tracks to high-confidence detections
        m1, ut1, ud1 = self._iou_match(active, hi_dets, self.match_iou)
        for ti, di in m1:
            self._update_track(active[ti], hi_dets[di])

        # Stage 2: rescue remaining active tracks using low-confidence detections (occlusion handling)
        rem_active = [active[i] for i in ut1]
        m2, ut2, _ = self._iou_match(rem_active, lo_dets, self.match_iou)
        for ti, di in m2:
            self._update_track(rem_active[ti], lo_dets[di])

        # Stage 3: match unconfirmed tentative tracks with leftover high-confidence detections
        rem_hi = [hi_dets[j] for j in ud1]
        m3, _, ud3 = self._iou_match(unconf, rem_hi, self.match_iou)
        for ti, di in m3:
            self._update_track(unconf[ti], rem_hi[di])

        # Spawn new tentative tracks from leftover high-conf detections
        for j in ud3:
            d = rem_hi[j]
            mean, cov = self.kf.initiate(xyxy_to_xyah(d.xyxy))
            area = max(0.0, (d.xyxy[2] - d.xyxy[0]) * (d.xyxy[3] - d.xyxy[1]))
            nt = ByteTrack(
                self.next_id, mean, cov, d.class_id, d.confidence,
                hits=1, activated=(self.min_hits <= 1), prev_area=area,
            )
            self.tracks.append(nt)
            self.next_id += 1

        lost_coasting = len(ut2)
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        out = [t for t in self.tracks if t.activated and t.time_since_update == 0]
        return out, lost_coasting
