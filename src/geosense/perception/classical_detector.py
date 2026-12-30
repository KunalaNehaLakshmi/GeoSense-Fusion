"""Classical (non-learned) detector: background-model segmentation -> morphology -> connected components.

Syllabus Unit 1 (non-contextual segmentation) used as a real detector for the static roadside camera.
It is a *development* detector (works on the synthetic renderer and on genuinely static scenes); the
production path is `YOLODetector` with fine-tuned weights.  Both expose `.predict(image) -> [Detection]`.
Appearance embedding = mean-centred, L2-normalised colour histogram of the blob (a cheap ReID cue).
"""
from __future__ import annotations
import numpy as np
from .detector import Detection


def colour_embedding(crop, bins=8):
    import cv2
    if crop.size == 0:
        return None
    h = np.concatenate([cv2.calcHist([crop], [c], None, [bins], [0, 256]).ravel() for c in range(3)])
    h = h / max(h.sum(), 1e-9); h = h - h.mean()
    return h / (np.linalg.norm(h) + 1e-9)


class MOGDetector:
    def __init__(self, history=150, var_threshold=28, min_area=18, learning_rate=0.003, embed=True):
        import cv2
        self.cv2 = cv2
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=False)
        self.min_area, self.lr, self.embed = min_area, learning_rate, embed
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)); self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))   # 7x7 inflated small blobs by ~0.5 m at 25 m -> pedestrians read as vehicles

    def warm_up(self, image):
        self.bg.apply(image, learningRate=0.05)

    def predict(self, image):
        cv2 = self.cv2
        fg = self.bg.apply(image, learningRate=self.lr)
        fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
        fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open), cv2.MORPH_CLOSE, self.k_close)
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a < self.min_area:
                continue
            conf = float(min(1.0, a / (w * h + 1e-9)) * min(1.0, a / 120.0))
            emb = colour_embedding(image[y:y + h, x:x + w]) if self.embed else None
            out.append(Detection((float(x), float(y), float(x + w), float(y + h)), conf, 0, emb))
        return out
