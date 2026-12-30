"""Phase 3: Controlled Camera Detector & Tracker Ablation on Real DeepSense Validation Frames (s20 / s21).

Compares YOLOv8n across imgsz (320, 416, 640), confidence thresholds (0.15, 0.25, 0.40),
YOLOv8s (if available), and DeepSORTTracker vs ByteTracker on GPU throughput, VRAM, track stability,
and downstream blockage onset correlation.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import discover_source
from geosense.perception.byte_tracker import ByteTracker
from geosense.perception.detector import Detection
from geosense.perception.tracking import DeepSORTTracker


TRAFFIC_CLASSES = [0, 1, 2, 3, 5, 7]
OUT_DIR = Path("results/real_data/camera_ablation")


def benchmark_config(model, imgs: list[np.ndarray], labels: np.ndarray, imgsz: int, conf: float, tracker_kind: str, device) -> dict:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    preds = []
    for b in range(0, len(imgs), 32):
        preds.extend(model.predict(imgs[b : b + 32], imgsz=imgsz, conf=conf, classes=TRAFFIC_CLASSES, device=device, verbose=False))

    if tracker_kind == "deepsort":
        trk = DeepSORTTracker(max_age=15, min_hits=2)
    else:
        trk = ByteTracker(high_thresh=max(conf, 0.30), low_thresh=0.10, max_age=15, min_hits=2)

    det_counts = []
    active_tracks = []
    track_ids_seen = set()
    center_occ_scores = []

    for r in preds:
        boxes = r.boxes
        dets = []
        max_occ = 0.0
        if boxes is not None and len(boxes) > 0:
            H, W = r.orig_shape
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            clss = boxes.cls.detach().cpu().numpy().astype(int)
            for b, cf, cl in zip(xyxy, confs, clss):
                nx1, ny1, nx2, ny2 = b[0] / W, b[1] / H, b[2] / W, b[3] / H
                dets.append(Detection((nx1, ny1, nx2, ny2), float(cf), int(cl)))
                bw = max(nx2 - nx1, 1e-6)
                ix = max(0.0, min(nx2, 0.65) - max(nx1, 0.35))
                if ix > 0:
                    max_occ = max(max_occ, (ix / bw) * float(cf))
        det_counts.append(len(dets))
        center_occ_scores.append(max_occ)

        if tracker_kind == "deepsort":
            trs = trk.update(dets)
        else:
            trs, _ = trk.update(dets)
        active_tracks.append(len(trs))
        for t in trs:
            track_ids_seen.add(t.track_id)

    elapsed = time.perf_counter() - t0
    vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
    from sklearn.metrics import average_precision_score
    y_bin = (labels == 1).astype(int)
    ap_center = float(average_precision_score(y_bin, center_occ_scores)) if len(np.unique(y_bin)) > 1 else 0.0
    return {
        "imgsz": imgsz,
        "conf": conf,
        "tracker": tracker_kind,
        "n_frames": len(imgs),
        "fps": round(len(imgs) / max(elapsed, 1e-6), 1),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(vram_mb, 1),
        "mean_dets": round(float(np.mean(det_counts)), 3),
        "mean_active_tracks": round(float(np.mean(active_tracks)), 3),
        "unique_track_ids": int(len(track_ids_seen)),
        "track_continuity_ratio": round(float(np.sum(active_tracks) / max(len(track_ids_seen), 1)), 2),
        "center_occ_raw_ap_y1": round(ap_center, 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Sample 600 contiguous validation frames from scenario 20 around positive blockage transitions
    eps20 = pd.read_pickle("data/processed/real_data/scenario20_episodes.pkl")
    target_ep = max(eps20, key=lambda e: int((e["blocked"] == 1).sum()))
    pos_idx = int(np.flatnonzero(target_ep["blocked"].to_numpy() == 1)[0])
    i0 = max(0, pos_idx - 200)
    sub = target_ep.iloc[i0 : i0 + 600].reset_index(drop=True)
    y_future = np.nan_to_num(sub["y_1"].to_numpy(float), nan=0.0)

    imgs = []
    with discover_source(20) as src:
        for _, row in sub.iterrows():
            raw = src.read_bytes(str(row["rgb_path"]))
            im = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            imgs.append(im)

    from ultralytics import YOLO
    device = 0 if torch.cuda.is_available() else "cpu"
    yolo_n = YOLO("artifacts/yolo/yolov8n.pt")

    rows = []
    for imgsz in (320, 416, 640):
        rows.append({"model": "yolov8n", **benchmark_config(yolo_n, imgs, y_future, imgsz, 0.25, "deepsort", device)})
    for conf in (0.15, 0.25, 0.40):
        rows.append({"model": "yolov8n", **benchmark_config(yolo_n, imgs, y_future, 416, conf, "bytetrack", device)})

    # Optional YOLOv8s comparison if available in cache or downloadable
    try:
        yolo_s_path = Path("artifacts/yolo/yolov8s.pt")
        yolo_s = YOLO(str(yolo_s_path) if yolo_s_path.exists() else "yolov8s.pt")
        rows.append({"model": "yolov8s", **benchmark_config(yolo_s, imgs, y_future, 416, 0.25, "bytetrack", device)})
    except Exception as exc:
        rows.append({"model": "yolov8s", "status": f"unavailable: {type(exc).__name__}: {exc}"})

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_DIR / "camera_ablation.csv", index=False)
    atomic_write_json(rows, OUT_DIR / "camera_ablation.json")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
