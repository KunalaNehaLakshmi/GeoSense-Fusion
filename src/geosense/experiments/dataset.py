"""Synthetic benchmark splits (seeds fixed -> reproducible) with per-sequence on-disk caching.

v4.1 changes: three training mountings (A, C, D) with two held-out mountings (B, E) for leave-camera-out tests;
training weather up to 0.9; pipeline-level sensor outage episodes; calibration artefacts (class model + measurement
bias/covariance) fitted on separate seeds with mountings A, C, D, F, G only."""
from __future__ import annotations
import pickle, time
from pathlib import Path
import numpy as np
from ..checkpointing import atomic_write_bytes
from ..processing.calibration import ensure_calibration
from ..processing.sequence import process_sequence

SIM_VERSION = "v4.1.0"
TRAIN_CAMS = ["A", "C", "D"]; TRAIN_W = [0.0, 0.0, 0.25, 0.5, 0.9]


def make_outages(seed, kind, duration=40.0):
    """kind: 'none' | 'mix' (each sensor fails once with p=0.5) | 'all' (every sensor fails once). 4-7 s windows, deterministic."""
    if kind == "none": return {}
    rng = np.random.default_rng(seed * 31 + 5); out = {}; p = 0.5 if kind == "mix" else 1.0
    for sensor in ("camera", "radar", "lidar"):
        if rng.random() < p:
            t0 = float(rng.uniform(6.0, duration - 12.0)); out[sensor] = [(t0, t0 + float(rng.uniform(4.0, 7.0)))]
    return out


SPECS = {   # split -> [(seed, camera, weather, outage_kind)]
    "train": [(100 + i, TRAIN_CAMS[i % 3], TRAIN_W[i % 5], "mix" if i % 5 in (1, 3) else "none") for i in range(18)],
    "val": [(200 + i, "AC"[i % 2], [0.0, 0.5, 0.9, 0.0, 0.5, 0.9][i], "mix" if i in (1, 4) else "none") for i in range(6)],
    "test_A": [(300 + i, "A", 0.0, "none") for i in range(6)],
    "test_B": [(400 + i, "B", 0.0, "none") for i in range(6)],        # held-out mounting
    "test_E": [(500 + i, "E", 0.0, "none") for i in range(6)],        # second held-out mounting (higher, steeper, shorter focal)
    "test_Bp": [(300 + i, "B", 0.0, "none") for i in range(6)],       # PAIRED: same scenes as test_A, only the mounting differs (B and E use different scenes, so A-vs-B differs in scene difficulty too)
    "test_Ep": [(300 + i, "E", 0.0, "none") for i in range(6)],
    "test_w05": [(300 + i, "A", 0.5, "none") for i in range(6)],      # same scenes as test_A, degraded
    "test_w09": [(300 + i, "A", 0.9, "none") for i in range(6)],
    "test_out": [(600 + i, "A", 0.0, "all") for i in range(6)],       # every sensor fails once per sequence
}
_CAL = {}


def get_calibration(cache_dir, log=lambda s: None):
    d = Path(cache_dir) / SIM_VERSION / "calibration"
    if str(d) not in _CAL: _CAL[str(d)] = ensure_calibration(d, log=log)
    return _CAL[str(d)]


def ensure_sequence(split, seed, camera, weather, outage, cache_dir):
    path = Path(cache_dir) / SIM_VERSION / f"{split}_{seed}_{camera}_{weather:g}_{outage}.pkl"
    if path.exists():
        with path.open("rb") as f: return pickle.load(f)
    cm, cal, _ = get_calibration(cache_dir)
    df, diag = process_sequence(seed, camera, weather, outages=make_outages(seed, outage), class_model=cm, calib=cal)
    df["split"] = split; df.attrs["outage"] = outage
    atomic_write_bytes(pickle.dumps((df, diag)), path)
    return df, diag


def build_all(cache_dir="data/processed/synthetic", splits=None, log=print):
    out = {}; t0 = time.time(); get_calibration(cache_dir, log)
    for split, specs in SPECS.items():
        if splits and split not in splits: continue
        out[split] = []
        for seed, cam, w, o in specs:
            out[split].append(ensure_sequence(split, seed, cam, w, o, cache_dir))
            log(f"[{time.time() - t0:6.0f}s] {split} seed={seed} cam={cam} weather={w:g} outage={o}")
    return out
