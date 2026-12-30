"""Measurement-model calibration: the two things the v0.4 diagnostics showed were wrong.

1. CLASS MODEL: the hand-tuned size rule labelled ~half of all pedestrians as vehicles. A small gradient-boosted
   classifier on camera-invariant metric features (metric width/height, range, pixel size, aspect) is trained on a
   calibration set that uses ONLY training mountings (A, C, D) and seeds disjoint from every benchmark split.
2. MEASUREMENT CALIBRATION: per sensor (and per estimated class for the camera) the systematic bias (median residual
   against ground truth) and the covariance scale are fitted so that the normalised estimation error squared (NEES)
   of the stated covariance is ~2 (2 degrees of freedom). `nees_report` is the consistency check.
Both artefacts are plain files so the real-data path can fit them on a labelled / surveyed calibration run.
"""
from __future__ import annotations
import json, pickle
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from ..checkpointing import atomic_write_bytes, atomic_write_json

CLASSES = ("pedestrian", "vehicle", "truck")
GATE_M = 2.5


def class_features(w_m, h_m, range_m, px_w, px_h, h_geo=0.0, elev=0.0):
    """Camera-invariant-as-possible features: metric size from pixel size x range, a ray-geometry height estimate, and the
    camera elevation angle to the target (so the model can learn the roof-surface inflation seen from raised mountings)."""
    return np.array([w_m, h_m, h_geo, range_m, px_w, px_h, px_w / max(px_h, 1e-6), elev], float)


def metric_height(cam, ground_xy, top_px, hmax=6.0):
    """Height of the point on the vertical line through the ground contact point that is closest to the top-of-box ray."""
    C, d = cam.pixel_to_ray(np.asarray(top_px, float)[None]); d = d[0]; ez = np.array([0.0, 0.0, 1.0])
    g = np.array([ground_xy[0], ground_xy[1], 0.0]) - C
    A = np.array([[d @ d, -(d @ ez)], [-(d @ ez), ez @ ez]]); b = np.array([d @ g, -(ez @ g)])
    try: s_, z = np.linalg.solve(A, b)
    except np.linalg.LinAlgError: return 0.0
    return float(np.clip(z, 0.0, hmax))


class ClassVoter:
    """Per-DeepSORT-track exponentially-decayed vote over class probabilities (stabilises single-frame errors)."""
    def __init__(self, decay=0.9): self.decay, self.acc = decay, {}

    def vote(self, track_id, probs):
        a = self.acc.get(track_id, np.zeros(len(CLASSES))) * self.decay + np.asarray(probs, float); self.acc[track_id] = a
        return CLASSES[int(np.argmax(a))]


@dataclass
class MeasurementCalibration:
    bias: dict = field(default_factory=dict)       # "source|class" -> [bx, by]   (subtract from the measurement)
    scale: dict = field(default_factory=dict)      # "source|class" -> covariance multiplier

    def apply(self, source, cls, z, R):
        key = f"{source}|{cls}"
        if key not in self.bias: key = f"{source}|any"
        b = np.asarray(self.bias.get(key, [0.0, 0.0]), float); s = float(self.scale.get(key, 1.0))
        return np.asarray(z, float) - b, np.asarray(R, float) * s

    def to_json(self): return {"bias": self.bias, "scale": self.scale}

    @classmethod
    def from_json(cls, d): return cls(d.get("bias", {}), d.get("scale", {}))


def _truth_at(scene, t):
    return [(a.pos(t), a.kind) for a in scene["actors"] if a.active(t) and 4 < a.x < 40]


def collect_samples(runs, frames=300, class_model=None, calib=None, cfg=None):
    """runs: [(seed, camera, weather)].  Returns measurement samples matched to ground truth (within 2.5 m)."""
    from .sequence import process_sequence
    from ..sim import scene as S
    out = []
    for seed, camera, weather in runs:
        log = []
        process_sequence(seed, camera, weather, cfg=cfg, max_frames=frames, return_diagnostics=False, class_model=class_model, calib=calib, meas_log=log)
        sc = S.build_scene(seed, S.SceneConfig(**{**(cfg or S.SceneConfig()).__dict__, 'weather': weather}))
        for e in log:
            truth = _truth_at(sc, e["k"] / 10.0)
            if not truth: continue
            d = [np.linalg.norm(np.asarray(e["z_raw"]) - p) for p, _ in truth]; j = int(np.argmin(d))
            if d[j] <= GATE_M: out.append({**e, "gt": truth[j][0], "true_class": truth[j][1], "camera_name": camera})
    return out


def fit_class_model(samples):
    from sklearn.ensemble import GradientBoostingClassifier
    cam = [s for s in samples if s["source"] == "camera" and s.get("feat") is not None]
    X = np.array([s["feat"] for s in cam]); y = np.array([CLASSES.index(s["true_class"]) for s in cam])
    if len(set(y)) < 2: raise ValueError("class model needs at least two classes in the calibration set")
    cnt = np.bincount(y, minlength=len(CLASSES)); w = (len(y) / (len(CLASSES) * np.maximum(cnt, 1)))[y]      # balanced: vehicles/trucks are rare
    return GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=0).fit(X, y, sample_weight=w)


def fit_calibration(samples, min_n=30):
    cal = MeasurementCalibration(); groups = {}
    for s in samples: groups.setdefault(f"{s['source']}|{s['cls']}", []).append(s)
    for key, g in groups.items():
        if len(g) < min_n: continue
        res = np.array([np.asarray(s["z_raw"]) - np.asarray(s["gt"]) for s in g]); bias = np.median(res, axis=0)
        r = res - bias; nees = np.array([ri @ np.linalg.solve(np.asarray(s["R"]), ri) for ri, s in zip(r, g)])
        cal.bias[key] = [float(bias[0]), float(bias[1])]
        cal.scale[key] = float(np.clip(np.median(nees) / 1.386, 0.1, 100.0))    # median of chi2_2 = 1.386; robust to outliers, which the EKF's robust update then down-weights; shrink limited to 10x
    for src in {k.split("|")[0] for k in cal.bias}:                       # fallback entry per source (only if no explicit '|any' group)
        if f"{src}|any" in cal.bias: continue
        ks = [k for k in cal.bias if k.startswith(src + "|")]
        cal.bias[f"{src}|any"] = np.mean([cal.bias[k] for k in ks], axis=0).tolist(); cal.scale[f"{src}|any"] = float(np.mean([cal.scale[k] for k in ks]))
    return cal


def nees_report(samples, calib: MeasurementCalibration | None = None):
    """Mean NEES per source against ground truth. A consistent sensor model gives ~2 (chi-square, 2 dof)."""
    rows = {}
    for s in samples:
        z, R = (np.asarray(s["z_raw"]), np.asarray(s["R"])) if calib is None else calib.apply(s["source"], s["cls"], s["z_raw"], s["R"])
        r = z - np.asarray(s["gt"]); rows.setdefault(s["source"], []).append(float(r @ np.linalg.solve(R, r)))
    return {k: {"mean_nees": float(np.mean(v)), "median_nees": float(np.median(v)), "n": len(v)} for k, v in rows.items()}


CAL_RUNS = [(900, "A", 0.0), (901, "C", 0.0), (902, "D", 0.25), (903, "F", 0.0), (904, "G", 0.0), (905, "A", 0.25),
            (906, "C", 0.0), (907, "F", 0.25), (908, "D", 0.0), (909, "G", 0.25)]      # train mountings + F,G; never B / E
CAL_CFG_KW = dict(n_ped=4, n_vehicle=8, n_truck=3)                                      # many large blockers: the rare classes must be learnable


def ensure_calibration(directory, frames=300, log=print):
    """Fit (or load) the class model + measurement calibration. Returns (class_model, MeasurementCalibration, report)."""
    d = Path(directory); d.mkdir(parents=True, exist_ok=True)
    cm_path, cal_path, rep_path = d / "class_model.pkl", d / "measurement_calibration.json", d / "calibration_report.json"
    if cm_path.exists() and cal_path.exists():
        return pickle.loads(cm_path.read_bytes()), MeasurementCalibration.from_json(json.loads(cal_path.read_text())), json.loads(rep_path.read_text()) if rep_path.exists() else {}
    log("calibration: pass 1 (class-model training data)")
    from ..sim import scene as S
    cfg = S.SceneConfig(**CAL_CFG_KW)
    s1 = collect_samples(CAL_RUNS, frames, cfg=cfg); cm = fit_class_model(s1)
    log("calibration: pass 2 (bias / covariance scale with the fitted class model)")
    s2 = collect_samples(CAL_RUNS, frames, class_model=cm, cfg=cfg); cal = fit_calibration(s2)
    cam = [s for s in s2 if s["source"] == "camera"]
    report = {"n_class_samples": len(s1), "n_calibration_samples": len(s2), "nees_before": nees_report(s2), "nees_after": nees_report(s2, cal),
              "camera_class_accuracy_estimated": float(np.mean([s["cls"] == s["true_class"] for s in cam])) if cam else None,
              "calibration": cal.to_json()}
    atomic_write_bytes(pickle.dumps(cm), cm_path); atomic_write_json(cal.to_json(), cal_path); atomic_write_json(report, rep_path)
    return cm, cal, report
