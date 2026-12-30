"""Interactive OpenCV bounding-box annotation tool for 200 sampled Day/Night frames (Phase 0.5).

Usage:
  python scripts/hand_label_frames.py --manifest results/real_data/phase0/detector_audit_sample_500.json --n 200
Keys inside OpenCV UI:
  - Drag mouse: draw bbox [class = current_cls (0=person, 1=vehicle)]
  - '0' / '1': switch class (0=person, 1=vehicle)
  - 'z': undo last box on current frame
  - 'n' or Enter/Space: save & next frame
  - 'b': previous frame
  - 'q': save & quit cleanly
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import discover_source

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "results/real_data/phase0/detector_audit_sample_500.json"
DEFAULT_OUT = ROOT / "results/real_data/phase0/hand_labels_200.json"


def select_200_balanced(sample_500: list[dict], n: int = 200, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    day = [r for r in sample_500 if r["lighting"] == "day"]
    night = [r for r in sample_500 if r["lighting"] == "night"]
    hd = min(n // 2, len(day))
    hn = min(n - hd, len(night))
    pick_d = [day[i] for i in sorted(rng.choice(len(day), size=hd, replace=False))] if hd else []
    pick_n = [night[i] for i in sorted(rng.choice(len(night), size=hn, replace=False))] if hn else []
    return pick_d + pick_n


def run_interactive(items: list[dict], out_path: Path) -> None:
    existing = {}
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        for row in data.get("frames", []):
            existing[(row["sid"], row["rgb_path"])] = row

    sources = {}
    idx = 0
    cur_cls = 1  # 0=person, 1=vehicle
    drawing = {"active": False, "x0": 0, "y0": 0, "x1": 0, "y1": 0}
    cls_names = {0: "person", 1: "vehicle"}

    try:
        while 0 <= idx < len(items):
            it = items[idx]
            sid = int(it["sid"])
            if sid not in sources:
                sources[sid] = discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw")
            src = sources[sid]
            key, _ = src.resolve_member(it["rgb_path"])
            im = cv2.imdecode(np.frombuffer(src.read_bytes(key), dtype=np.uint8), cv2.IMREAD_COLOR) if key else np.zeros((540, 960, 3), np.uint8)
            rec = existing.get((sid, it["rgb_path"]), {**it, "boxes": []})

            win = "GeoSense Hand Labeler (0=person, 1=vehicle, z=undo, Space/n=next, q=quit)"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)

            def _mouse(ev, x, y, _flags, _param):
                if ev == cv2.EVENT_LBUTTONDOWN:
                    drawing.update(active=True, x0=x, y0=y, x1=x, y1=y)
                elif ev == cv2.EVENT_MOUSEMOVE and drawing["active"]:
                    drawing.update(x1=x, y1=y)
                elif ev == cv2.EVENT_LBUTTONUP and drawing["active"]:
                    drawing["active"] = False
                    x0, y0 = min(drawing["x0"], x), min(drawing["y0"], y)
                    x1, y1 = max(drawing["x0"], x), max(drawing["y0"], y)
                    if x1 - x0 >= 4 and y1 - y0 >= 4:
                        rec["boxes"].append({"cls": cls_names[cur_cls], "xyxy": [int(x0), int(y0), int(x1), int(y1)]})

            cv2.setMouseCallback(win, _mouse)
            while True:
                vis = im.copy()
                for b in rec["boxes"]:
                    x0, y0, x1, y1 = b["xyxy"]
                    col = (0, 255, 0) if b["cls"] == "person" else (0, 180, 255)
                    cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
                    cv2.putText(vis, b["cls"], (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
                if drawing["active"]:
                    cv2.rectangle(vis, (drawing["x0"], drawing["y0"]), (drawing["x1"], drawing["y1"]), (255, 255, 0), 1)
                cv2.putText(vis, f"[{idx+1}/{len(items)}] s{sid} ({it['lighting']}) cls={cls_names[cur_cls]} boxes={len(rec['boxes'])}",
                            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.imshow(win, vis)
                k = cv2.waitKey(30) & 0xFF
                if k == ord("0"):
                    cur_cls = 0
                elif k == ord("1"):
                    cur_cls = 1
                elif k == ord("z") and rec["boxes"]:
                    rec["boxes"].pop()
                elif k in (ord("n"), 13, 32):
                    existing[(sid, it["rgb_path"])] = rec
                    idx += 1
                    break
                elif k == ord("b"):
                    existing[(sid, it["rgb_path"])] = rec
                    idx = max(0, idx - 1)
                    break
                elif k == ord("q"):
                    existing[(sid, it["rgb_path"])] = rec
                    idx = len(items)
                    break
    finally:
        cv2.destroyAllWindows()
        for s in sources.values():
            s.close()

    atomic_write_json({"n_target": len(items), "n_annotated": len(existing), "frames": list(existing.values())}, out_path)
    print(f"Saved {len(existing)} annotations to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--export-manifest-only", action="store_true", help="Write the balanced 200-frame unlabeled template without opening GUI.")
    args = ap.parse_args()

    mdata = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = select_200_balanced(mdata["frames"], n=args.n, seed=42)
    if args.export_manifest_only:
        atomic_write_json({"status": "pending_human_boxes", "n_frames": len(selected), "frames": selected}, args.out)
        print(f"Exported balanced 200-frame manifest ({sum(r['lighting']=='day' for r in selected)} day, "
              f"{sum(r['lighting']=='night' for r in selected)} night) to {args.out}")
    else:
        run_interactive(selected, args.out)


if __name__ == "__main__":
    main()
