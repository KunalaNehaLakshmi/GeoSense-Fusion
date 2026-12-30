"""Phase 0.5: YOLOv8n vs Largest Available YOLO (YOLOv8s) & Track Fragmentation Audit on 500 Sampled Frames (Half Night)."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import discover_source
from geosense.perception.detector import Detection
from geosense.perception.tracking import DeepSORTTracker

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
CACHE_DIR = ROOT / "artifacts/detection_cache"
OUT_DIR = ROOT / "results/real_data/phase0"
TRAFFIC_CLASSES = {0, 1, 2, 3, 5, 7}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _box_iou(a: list[float], b: list[float]) -> float:
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def _match_detections(preds: list[dict], refs: list[dict], iou_thr: float = 0.50) -> tuple[int, int, int]:
    """Greedy IoU matching returning (tp, fp, fn) regardless of fine-grained vehicle/person class or per class."""
    used = set()
    tp = 0
    for p in sorted(preds, key=lambda d: -d["conf"]):
        best_j, best_iou = -1, 0.0
        for j, r in enumerate(refs):
            if j in used:
                continue
            iou = _box_iou(p["xyxy"], r["xyxy"])
            if iou >= iou_thr and iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0:
            used.add(best_j)
            tp += 1
    fp = len(preds) - tp
    fn = len(refs) - tp
    return tp, fp, fn


def _build_500_sample_clips() -> tuple[list[dict], list[dict]]:
    """Select 5 day clips (50 frames each = 250) and 5 night/low-light clips (50 frames each = 250)."""
    clips = []
    # Day clips across 5 scenarios (vis_brightness >= 0.41 and near blockage events)
    for sid, ep_idx in ((17, 0), (20, 0), (21, 0), (24, 0), (25, 0)):
        ep = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")[ep_idx].reset_index(drop=True)
        blk_idx = np.flatnonzero(ep["blocked"].to_numpy() == 1)
        st = max(0, int(blk_idx[min(len(blk_idx) - 1, len(blk_idx) // 3)]) - 25) if len(blk_idx) else 100
        st = min(st, len(ep) - 50)
        clips.append({"clip_id": f"day_s{sid}_ep{ep_idx}_{st}", "sid": sid, "ep_idx": ep_idx, "lighting": "day", "start": st, "len": 50, "df": ep.iloc[st : st + 50]})

    # Night clips: s17 ep3 is true night (br=0.06..0.25); plus s28 ep0 dark tail/region where br < 0.25
    ep17n = pd.read_pickle(PROC / "scenario17_episodes.pkl")[3].reset_index(drop=True)
    for k, st in enumerate((200, 1500, 3500, 6000)):
        clips.append({"clip_id": f"night_s17_ep3_{st}", "sid": 17, "ep_idx": 3, "lighting": "night", "start": st, "len": 50, "df": ep17n.iloc[st : st + 50]})

    # Find lowest-brightness 50-frame segment in s28 or ep17n (fallback ep17n @ 8000 if s28 <0.25 shorter than 50)
    ep28 = pd.read_pickle(PROC / "scenario28_episodes.pkl")[0].reset_index(drop=True)
    roll50 = ep28["vis_brightness"].rolling(50).mean()
    s28_best_end = int(roll50.idxmin()) if roll50.notna().any() else 50
    if float(roll50.iloc[s28_best_end]) < 0.25:
        st28 = max(0, s28_best_end - 49)
        clips.append({"clip_id": f"night_s28_ep0_{st28}", "sid": 28, "ep_idx": 0, "lighting": "night", "start": st28, "len": 50, "df": ep28.iloc[st28 : st28 + 50]})
    else:
        clips.append({"clip_id": "night_s17_ep3_8000", "sid": 17, "ep_idx": 3, "lighting": "night", "start": 8000, "len": 50, "df": ep17n.iloc[8000:8050]})

    frames = []
    for cl in clips:
        for local_i, (_, row) in enumerate(cl["df"].iterrows()):
            frames.append({
                "clip_id": cl["clip_id"],
                "sid": int(cl["sid"]),
                "ep_idx": int(cl["ep_idx"]),
                "frame_in_ep": int(cl["start"] + local_i),
                "sample_index": int(row["sample_index"]),
                "lighting": cl["lighting"],
                "vis_brightness": round(float(row["vis_brightness"]), 4),
                "rgb_path": str(row["rgb_path"]),
            })
    return clips, frames


def _run_or_load_yolo(model_path: Path, imgsz: int, conf: float, frames: list[dict], decoded_imgs: list[np.ndarray], device: str | int) -> list[list[dict]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(json.dumps({
        "ckpt_sha": _sha256_file(model_path), "imgsz": imgsz, "conf": conf,
        "frames": [(r["sid"], r["rgb_path"]) for r in frames],
    }, sort_keys=True).encode()).hexdigest()[:24]
    cache_file = CACHE_DIR / f"audit05_{model_path.stem}_{imgsz}_{cache_key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))["detections"]

    mdl = YOLO(str(model_path))
    all_dets = []
    for i in range(0, len(decoded_imgs), 32):
        res_list = mdl.predict(decoded_imgs[i : i + 32], imgsz=imgsz, conf=conf, device=device, verbose=False)
        for res in res_list:
            fd = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                cls = res.boxes.cls.cpu().numpy().astype(int)
                cf = res.boxes.conf.cpu().numpy()
                for box, c, sc in zip(xyxy, cls, cf):
                    if int(c) in TRAFFIC_CLASSES:
                        fd.append({"cls": int(c), "conf": round(float(sc), 4), "xyxy": [round(float(v), 2) for v in box]})
            all_dets.append(fd)
    atomic_write_json({"model": model_path.name, "imgsz": imgsz, "conf": conf, "detections": all_dets}, cache_file)
    return all_dets


def _measure_fragmentation(clips: list[dict], dets: list[list[dict]], img_whs: list[tuple[int, int]]) -> dict:
    """Measure DeepSORT track counts, durations, and <=3-frame fragments per lighting condition."""
    pos = 0
    stats = {"all": [], "day": [], "night": []}
    for cl in clips:
        n_f = cl["len"]
        trk = DeepSORTTracker(max_age=15, min_hits=2)
        track_frames: dict[int, int] = {}
        zero_frames = 0
        for j in range(n_f):
            w, h = img_whs[pos + j]
            cur = [
                Detection(
                    xyxy=tuple(float(v) for v in d["xyxy"]),
                    confidence=float(d["conf"]),
                    class_id=int(d["cls"]),
                )
                for d in dets[pos + j]
            ]
            tracks = trk.update(cur)
            if len(tracks) == 0:
                zero_frames += 1
            for t in tracks:
                track_frames[t.track_id] = track_frames.get(t.track_id, 0) + 1
        pos += n_f
        durs = list(track_frames.values())
        entry = {
            "n_unique_tracks": len(durs),
            "mean_track_len_frames": float(np.mean(durs)) if durs else 0.0,
            "short_frag_le3_frac": float(np.mean([d <= 3 for d in durs])) if durs else 0.0,
            "zero_track_frame_frac": float(zero_frames / n_f),
        }
        stats["all"].append(entry)
        stats[cl["lighting"]].append(entry)

    out = {}
    for k, rows in stats.items():
        out[k] = {
            "n_clips": len(rows),
            "mean_unique_tracks_per_50f_clip": round(float(np.mean([r["n_unique_tracks"] for r in rows])), 2),
            "mean_track_len_frames": round(float(np.mean([r["mean_track_len_frames"] for r in rows])), 2),
            "short_frag_le3_frac": round(float(np.mean([r["short_frag_le3_frac"] for r in rows])), 4),
            "zero_track_frame_frac": round(float(np.mean([r["zero_track_frame_frac"] for r in rows])), 4),
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    clips, frames = _build_500_sample_clips()
    atomic_write_json({"n_frames": len(frames), "frames": frames}, OUT_DIR / "detector_audit_sample_500.json")

    # Decode frames via discover_source
    decoded, whs = [], []
    sources = {sid: discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") for sid in sorted({r["sid"] for r in frames})}
    try:
        for r in frames:
            src = sources[r["sid"]]
            key, _ = src.resolve_member(r["rgb_path"])
            im = cv2.imdecode(np.frombuffer(src.read_bytes(key), dtype=np.uint8), cv2.IMREAD_COLOR) if key else None
            if im is None:
                im = np.zeros((540, 960, 3), dtype=np.uint8)
            decoded.append(im)
            whs.append((im.shape[1], im.shape[0]))
    finally:
        for s in sources.values():
            s.close()

    wn = ROOT / "artifacts/yolo/yolov8n.pt"
    ws = ROOT / "artifacts/yolo/yolov8s.pt"
    # Largest available pseudo-reference: yolov8s @ imgsz=640, conf=0.20
    det_s640 = _run_or_load_yolo(ws, 640, 0.20, frames, decoded, device)
    det_n320 = _run_or_load_yolo(wn, 320, 0.25, frames, decoded, device)  # config default
    det_n416 = _run_or_load_yolo(wn, 416, 0.25, frames, decoded, device)  # extract_real_vision default

    def _score_against_ref(preds, refs):
        agg = {"all": [0, 0, 0], "day": [0, 0, 0], "night": [0, 0, 0]}
        for f, p, r in zip(frames, preds, refs):
            tp, fp, fn = _match_detections(p, r, iou_thr=0.50)
            for grp in ("all", f["lighting"]):
                agg[grp][0] += tp; agg[grp][1] += fp; agg[grp][2] += fn
        out = {}
        for grp, (tp, fp, fn) in agg.items():
            pr = tp / max(tp + fp, 1)
            rc = tp / max(tp + fn, 1)
            f1 = 2 * pr * rc / max(pr + rc, 1e-9)
            out[grp] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}
        return out

    res = {
        "n_frames": len(frames),
        "n_day": sum(r["lighting"] == "day" for r in frames),
        "n_night": sum(r["lighting"] == "night" for r in frames),
        "day_mean_brightness": round(float(np.mean([r["vis_brightness"] for r in frames if r["lighting"] == "day"])), 4),
        "night_mean_brightness": round(float(np.mean([r["vis_brightness"] for r in frames if r["lighting"] == "night"])), 4),
        "pseudo_reference": "yolov8s.pt @ imgsz=640, conf=0.20 (largest locally cached YOLO weight)",
        "yolov8n_320_vs_yolov8s_640": _score_against_ref(det_n320, det_s640),
        "yolov8n_416_vs_yolov8s_640": _score_against_ref(det_n416, det_s640),
        "track_fragmentation_deepsort": {
            "yolov8n_320": _measure_fragmentation(clips, det_n320, whs),
            "yolov8n_416": _measure_fragmentation(clips, det_n416, whs),
            "yolov8s_640": _measure_fragmentation(clips, det_s640, whs),
        },
    }
    atomic_write_json(res, OUT_DIR / "detector_audit.json")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
