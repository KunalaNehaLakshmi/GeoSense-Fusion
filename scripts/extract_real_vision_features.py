"""Phase 5: Real-data camera feature extraction using YOLOv8n (GPU batched) + Farneback optical flow + DeepSORT.

Extracts 2D image-plane detections, optical flow, and DeepSORT track kinematics strictly per
contiguous episode (never across episode boundaries) without fabricating 3D geometry.
Supports both extracted directories and direct ZIP image reading (`cv2.imdecode`).
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import argparse, json, sys, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import BLOCKAGE_SCENARIOS, discover_source
from geosense.perception.detector import Detection
from geosense.perception.optical_flow import dense_optical_flow
from geosense.perception.tracking import DeepSORTTracker


TRAFFIC_CLASSES = {0, 1, 2, 3, 5, 7}  # COCO: person, bicycle, car, motorcycle, bus, truck
INTERIM_DIR = Path("data/interim/real_data")
FEAT_DIR = Path("data/features/real_data")

VISION_COLS = [
    "cam_ok",
    "vis_contrast",
    "vis_sharpness",
    "vis_brightness",
    "vis_flow_center",
    "vis_flow_edge",
    "vis_flow_u",
    "vis_flow_v",
    "yolo_n_det",
    "yolo_person_cnt",
    "yolo_veh_cnt",
    "yolo_max_conf",
    "yolo_max_area",
    "yolo_max_h",
    "yolo_center_occ",
    "yolo_center_conf",
    "yolo_center_area",
    "yolo_center_h",
    "yolo_min_cdist",
    "trk_n_active",
    "trk_center_vx",
    "trk_center_vy",
    "trk_center_closing",
]


def _extract_scenario_vision(
    scenario_id: int,
    model,
    device: str | int,
    batch_size: int = 64,
    imgsz: int = 416,
    conf: float = 0.25,
    flow_size: tuple[int, int] = (160, 90),
    force: bool = False,
) -> dict:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    out_pkl = FEAT_DIR / f"vision_s{scenario_id}.pkl"
    meta_json = FEAT_DIR / f"vision_s{scenario_id}_meta.json"
    interim_pkl = INTERIM_DIR / f"scenario{scenario_id}.pkl"
    if not interim_pkl.exists():
        raise FileNotFoundError(f"Run Phase 4 validation first: missing {interim_pkl}")

    df = pd.read_pickle(interim_pkl)
    if out_pkl.exists() and meta_json.exists() and not force:
        m = json.loads(meta_json.read_text(encoding="utf-8"))
        if m.get("rows") == len(df) and m.get("status") == "complete":
            return {**m, "cached": True}

    t0 = time.perf_counter()
    n = len(df)
    feats = np.zeros((n, len(VISION_COLS)), dtype=np.float32)
    corrupt_imgs = 0

    with discover_source(scenario_id) as src, ThreadPoolExecutor(max_workers=8) as pool:
        def _decode_extracted(path_str: str):
            if not path_str:
                return None
            return cv2.imread(str(src.data_root / path_str), cv2.IMREAD_REDUCED_COLOR_2)

        def _decode_bytes(raw: bytes | None):
            if raw is None:
                return None
            return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_2)

        for ep_id, idx_list in df.groupby("episode_id", sort=False).groups.items():
            ep_idx = np.asarray(list(idx_list), dtype=int)
            tracker = DeepSORTTracker(max_age=15, min_hits=2)
            prev_gray = None
            prev_tr_centers: dict[int, tuple[float, float]] = {}

            for b0 in range(0, len(ep_idx), batch_size):
                chunk_idx = ep_idx[b0:b0 + batch_size]
                keys = [df["rgb_path"].iloc[int(ridx)] for ridx in chunk_idx]
                if src.mode == "extracted":
                    decoded = list(pool.map(_decode_extracted, keys))
                else:
                    # ZipFile reads are not thread-safe, so read compressed bytes sequentially and decode in threads
                    raw_bytes = [src.read_bytes(k) if k else None for k in keys]
                    decoded = list(pool.map(_decode_bytes, raw_bytes))

                imgs = []
                valid_mask = []
                for img in decoded:
                    if img is None:
                        corrupt_imgs += 1
                        imgs.append(np.zeros((flow_size[1], flow_size[0], 3), dtype=np.uint8))
                        valid_mask.append(False)
                    else:
                        imgs.append(img)
                        valid_mask.append(True)

                preds = model.predict(
                    imgs,
                    imgsz=imgsz,
                    conf=conf,
                    classes=list(TRAFFIC_CLASSES),
                    device=device,
                    verbose=False,
                )

                for j, ridx in enumerate(chunk_idx):
                    if not valid_mask[j]:
                        continue
                    img = imgs[j]
                    H, W = img.shape[:2]
                    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), flow_size)
                    brightness = float(small.mean() / 255.0)
                    contrast = float(small.std() / 64.0)
                    sharp = float(min(cv2.Laplacian(small, cv2.CV_32F).var() / 400.0, 3.0))
                    cam_ok = 1.0 if contrast >= 0.08 else 0.0

                    flow = dense_optical_flow(prev_gray, small) if prev_gray is not None else None
                    prev_gray = small
                    if flow is not None:
                        mag = np.hypot(flow[..., 0], flow[..., 1])
                        fw = flow_size[0]
                        c_mag = float(mag[:, fw // 3 : 2 * fw // 3].mean())
                        e_mag = float(mag.mean())
                        mean_u = float(flow[:, fw // 3 : 2 * fw // 3, 0].mean())
                        mean_v = float(flow[:, fw // 3 : 2 * fw // 3, 1].mean())
                    else:
                        c_mag = e_mag = mean_u = mean_v = 0.0

                    boxes = preds[j].boxes
                    dets = []
                    n_person = 0
                    n_veh = 0
                    max_conf = 0.0
                    max_area = 0.0
                    max_h = 0.0
                    c_occ = 0.0
                    c_conf = 0.0
                    c_area = 0.0
                    c_h = 0.0
                    min_cdist = 1.0

                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.detach().cpu().numpy()
                        confs = boxes.conf.detach().cpu().numpy()
                        clss = boxes.cls.detach().cpu().numpy().astype(int)
                        for b, cf, cl in zip(xyxy, confs, clss):
                            x1, y1, x2, y2 = map(float, b)
                            nx1, ny1, nx2, ny2 = x1 / W, y1 / H, x2 / W, y2 / H
                            bw, bh = max(0.0, nx2 - nx1), max(0.0, ny2 - ny1)
                            area = bw * bh
                            cx = 0.5 * (nx1 + nx2)
                            cdist = abs(cx - 0.5)
                            min_cdist = min(min_cdist, cdist)
                            max_conf = max(max_conf, float(cf))
                            max_area = max(max_area, area)
                            max_h = max(max_h, bh)
                            if cl == 0:
                                n_person += 1
                            else:
                                n_veh += 1
                            ix = max(0.0, min(nx2, 0.65) - max(nx1, 0.35))
                            occ = ix / max(bw, 1e-6) if bw > 0 else 0.0
                            if occ > 0 or cdist < 0.2:
                                c_occ = max(c_occ, occ)
                                c_conf = max(c_conf, float(cf))
                                c_area = max(c_area, area)
                                c_h = max(c_h, bh)
                            dets.append(Detection((nx1, ny1, nx2, ny2), float(cf), int(cl)))

                    tracks = tracker.update(dets)
                    c_vx = 0.0
                    c_vy = 0.0
                    c_close = 0.0
                    best_cd = 1e9
                    new_centers = {}
                    for tr in tracks:
                        tx1, ty1, tx2, ty2 = tr.box
                        tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
                        new_centers[tr.track_id] = (tcx, tcy)
                        if tr.track_id in prev_tr_centers:
                            px, py = prev_tr_centers[tr.track_id]
                            vx, vy = tcx - px, tcy - py
                            cd = abs(tcx - 0.5)
                            if cd < best_cd:
                                best_cd = cd
                                c_vx, c_vy = vx, vy
                                c_close = -np.sign(tcx - 0.5) * vx if abs(tcx - 0.5) > 1e-3 else 0.0
                    prev_tr_centers = new_centers

                    feats[ridx] = [
                        cam_ok,
                        contrast,
                        sharp,
                        brightness,
                        c_mag,
                        e_mag,
                        mean_u,
                        mean_v,
                        float(min(len(dets), 10)) / 10.0,
                        float(min(n_person, 10)) / 10.0,
                        float(min(n_veh, 10)) / 10.0,
                        max_conf,
                        max_area,
                        max_h,
                        c_occ,
                        c_conf,
                        c_area,
                        c_h,
                        min_cdist,
                        float(min(len(tracks), 10)) / 10.0,
                        c_vx,
                        c_vy,
                        c_close,
                    ]

    vis_df = pd.DataFrame(feats, columns=VISION_COLS)
    vis_df["scenario_id"] = scenario_id
    vis_df["sample_index"] = df["sample_index"].to_numpy()
    vis_df.to_pickle(out_pkl)
    elapsed = time.perf_counter() - t0
    meta = {
        "scenario_id": scenario_id,
        "source_mode": src.mode,
        "rows": n,
        "corrupt_images": corrupt_imgs,
        "elapsed_seconds": round(elapsed, 2),
        "fps": round(n / max(elapsed, 1e-6), 1),
        "status": "complete",
        "cached": False,
    }
    atomic_write_json(meta, meta_json)
    print(f"vision s{scenario_id:02d} ({src.mode}): {n} imgs in {elapsed:.1f}s ({meta['fps']} FPS), corrupt={corrupt_imgs}", flush=True)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", type=int, nargs="+", default=list(BLOCKAGE_SCENARIOS))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    from ultralytics import YOLO
    device = 0 if torch.cuda.is_available() else "cpu"
    weights = Path("artifacts/yolo/yolov8n.pt")
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights) if weights.exists() else "yolov8n.pt")
    for sid in args.scenarios:
        _extract_scenario_vision(sid, model, device=device, batch_size=args.batch_size, imgsz=args.imgsz, force=args.force)


if __name__ == "__main__":
    main()
