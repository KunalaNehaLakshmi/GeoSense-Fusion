"""Phase 26 Phase 4: Fast GPU-batched YOLOv8s raw detection extraction & caching for MM6 scenarios.

Reads ZIP archives strictly in ascending `header_offset` (`infolist()`) order so compressed
archive I/O achieves ~130+ fps instead of random-seek 40 fps, then maps detections back to
episode row order `(N, MAX_DETS=12, 6)` in `results/real_data/phase26/object_cache/dets_yolov8s_s{sid}.npz`.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.real_dataset import discover_source

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
CACHE_OUT = ROOT / "results/real_data/phase26/object_cache"
WEIGHTS = ROOT / "artifacts/yolo/yolov8s.pt"
TRAFFIC_CLASSES = {0, 1, 2, 3, 5, 7}
MAX_DETS = 12


def _extract_scenario(sid: int, mdl: YOLO, imgsz: int = 416, conf: float = 0.20, batch_size: int = 64, device: int | str = 0) -> dict:
    out_npz = CACHE_OUT / f"dets_yolov8s_s{sid}.npz"
    eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
    df = pd.concat([e.reset_index(drop=True) for e in eps], ignore_index=True)
    n = len(df)
    ckpt_sha = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()[:16]
    if out_npz.exists():
        z = np.load(out_npz)
        if len(z["dets"]) == n and str(z["ckpt_sha"]) == ckpt_sha:
            print(f"[s{sid:02d}] cached ({n} frames), skipping.", flush=True)
            return {"scenario_id": sid, "rows": n, "cached": True, "ckpt_sha": ckpt_sha}

    t0 = time.perf_counter()
    dets = np.zeros((n, MAX_DETS, 6), dtype=np.float16)
    n_boxes = 0
    rgb_paths = df["rgb_path"].tolist()

    def _dec_zip(raw: bytes | None):
        if not raw:
            return np.zeros((270, 480, 3), dtype=np.uint8)
        im = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        return im if im is not None else np.zeros((270, 480, 3), dtype=np.uint8)

    def _dec_file(p: Path | None):
        if p is None or not p.is_file():
            return np.zeros((270, 480, 3), dtype=np.uint8)
        im = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_2)
        return im if im is not None else np.zeros((270, 480, 3), dtype=np.uint8)

    with discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") as src, ThreadPoolExecutor(max_workers=8) as pool:
        if src.mode == "zip":
            # Sort frame reads strictly by ascending ZIP header_offset (sequential disk read -> 3x speedup!)
            items = []
            for row_i, rp in enumerate(rgb_paths):
                key, _ = src.resolve_member(rp)
                if key is not None:
                    off = src._zf.getinfo(key).header_offset
                    items.append((off, row_i, key))
            items.sort(key=lambda x: x[0])
        else:
            items = [(row_i, row_i, src.resolve_member(rp)[0]) for row_i, rp in enumerate(rgb_paths)]

        total = len(items)
        for b0 in range(0, total, batch_size):
            batch_items = items[b0 : b0 + batch_size]
            row_idxs = [it[1] for it in batch_items]
            keys = [it[2] for it in batch_items]
            if src.mode == "extracted":
                imgs = list(pool.map(_dec_file, [src.data_root / k if k else None for k in keys]))
            else:
                raws = [src.read_bytes(k) for k in keys]
                imgs = list(pool.map(_dec_zip, raws))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res_list = mdl.predict(imgs, imgsz=imgsz, conf=conf, device=device, half=(device != "cpu"), verbose=False)
            for j, res in enumerate(res_list):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                ih, iw = imgs[j].shape[:2]
                xyxyn = res.boxes.xyxy.cpu().numpy()
                xyxyn[:, [0, 2]] /= max(float(iw), 1.0)
                xyxyn[:, [1, 3]] /= max(float(ih), 1.0)
                cls = res.boxes.cls.cpu().numpy().astype(int)
                cf = res.boxes.conf.cpu().numpy()
                keep = [k for k, c in enumerate(cls) if int(c) in TRAFFIC_CLASSES]
                if not keep:
                    continue
                keep = sorted(keep, key=lambda k: -float(cf[k]))[:MAX_DETS]
                ri = row_idxs[j]
                for slot, k in enumerate(keep):
                    dets[ri, slot, :4] = np.clip(xyxyn[k], 0.0, 1.0)
                    dets[ri, slot, 4] = float(cf[k])
                    dets[ri, slot, 5] = float(cls[k])
                    n_boxes += 1

            if (b0 // batch_size) % 250 == 0 and b0 > 0:
                el = time.perf_counter() - t0
                print(f"  [s{sid:02d}] {b0}/{total} ({100.0*b0/total:.1f}%, {b0/max(el,1e-6):.1f} fps) [{el:.1f}s]", flush=True)

    buf = io.BytesIO()
    np.savez_compressed(buf, dets=dets, ckpt_sha=np.array(ckpt_sha), sample_index=df["sample_index"].to_numpy(np.int64))
    atomic_write_bytes(buf.getvalue(), out_npz)
    el = round(time.perf_counter() - t0, 2)
    print(f"[s{sid:02d}] DONE {n} frames, {n_boxes} traffic boxes ({n/max(el,1e-6):.1f} fps) in {el}s", flush=True)
    return {"scenario_id": sid, "rows": n, "boxes": n_boxes, "elapsed_s": el, "fps": round(n / max(el, 1e-6), 1), "ckpt_sha": ckpt_sha}


def main() -> None:
    CACHE_OUT.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    mdl = YOLO(str(WEIGHTS))
    sids = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [21, 24, 17, 20, 25, 28]
    meta = []
    for sid in sids:
        meta.append(_extract_scenario(sid, mdl, imgsz=416, conf=0.20, batch_size=64, device=device))
    atomic_write_json({"weights": str(WEIGHTS.relative_to(ROOT)), "imgsz": 416, "conf": 0.20, "scenarios": meta}, CACHE_OUT / "extraction_meta.json")


if __name__ == "__main__":
    main()
