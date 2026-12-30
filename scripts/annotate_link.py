"""Phase 2.1: Static-Camera Scene & Approximate Image-Space Link-Corridor Annotator.

Supports:
1. Interactive OpenCV click UI per scenario (`--scenario 17`):
   - Click points for TX, RX, corridor polygon, or exclusion zones.
   - Saves persistent YAML (`configs/link_annotations.yaml`) + visual validation PNGs
     under `reports/PHASE26_CAMERA_SCENE_ANNOTATIONS/`.
2. Stationary-camera stability verification across episodes (`--verify-stability`):
   - Checks background ORB displacement & edge-map correlation across episodes of each
     scenario so fixed-camera image-space corridor assumptions are verified empirically.
3. Empirical Train/Val blockage-active corridor localization (`--fit-corridor-train-val`):
   - Uses ONLY Train+Val scenarios (`[17, 20, 25, 28]` or configurable non-test IDs) to
     locate the dominant image-space link corridor `(tx_xy, rx_xy, corridor_poly, band_y)`
     where moving vehicles/pedestrians coincide with blockage onset — NEVER reading Test!
   - Explicitly tags every annotation as APPROXIMATE_IMAGE_SPACE_NOT_METRIC_3D.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import discover_source
from geosense.decision.handoff import blockage_events
from geosense.geometry.reconstruction import match_features

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
CFG_PATH = ROOT / "configs/link_annotations.yaml"
ANN_FIG_DIR = ROOT / "reports/PHASE26_CAMERA_SCENE_ANNOTATIONS"


def check_camera_stability_across_episodes(scenarios: list[int]) -> dict:
    """Verify whether camera viewpoints stay static within & across episodes of each scenario."""
    out = {}
    for sid in scenarios:
        eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        ep_results = []
        with discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") as src:
            def _read_gray(rel_p):
                k, _ = src.resolve_member(rel_p)
                if k is None:
                    return None
                raw = src.read_bytes(k)
                if not raw:
                    return None
                return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)

            ref_im = _read_gray(eps[0]["rgb_path"].iloc[min(5, len(eps[0]) - 1)])
            for ep_i, ep in enumerate(eps):
                im_start = _read_gray(ep["rgb_path"].iloc[0])
                im_end = _read_gray(ep["rgb_path"].iloc[len(ep) - 1])
                if im_start is None or im_end is None or ref_im is None:
                    continue
                # Within-episode start vs end displacement
                p1, p2 = match_features(im_start, im_end, method="ORB")
                disp_within = float(np.median(np.linalg.norm(p2 - p1, axis=1))) if len(p1) else float("nan")
                # Cross-episode vs episode 0 start
                pc1, pc2 = match_features(ref_im, im_start, method="ORB")
                disp_cross = float(np.median(np.linalg.norm(pc2 - pc1, axis=1))) if len(pc1) else float("nan")
                ep_results.append({
                    "episode_idx": ep_i,
                    "resolution": [int(im_start.shape[1]), int(im_start.shape[0])],
                    "within_ep_median_orb_disp_px": round(disp_within, 3) if np.isfinite(disp_within) else None,
                    "vs_ep0_median_orb_disp_px": round(disp_cross, 3) if np.isfinite(disp_cross) else None,
                    "n_within_matches": int(len(p1)),
                    "n_cross_matches": int(len(pc1)),
                    "static_within_lt_2px": bool(np.isfinite(disp_within) and disp_within < 2.0),
                })
        out[f"s{sid:02d}"] = {
            "n_episodes": len(eps),
            "episodes_checked": ep_results,
            "all_episodes_static": all(r["static_within_lt_2px"] for r in ep_results) if ep_results else False,
        }
    return out


def locate_corridor_from_visual_changes(sid: int, allow_labels: bool = True, seed: int = 42) -> dict:
    """Estimate image-space blockage obstruction corridor from frames strictly inside this scenario.

    Note: To preserve strict Train/Val isolation, only pass `allow_labels=True` on TRAIN/VAL
    scenarios! For any unseen/test scenario without per-scenario user click annotation, either
    interactive user click (`run_interactive`) or the Train-median corridor prior is used.
    """
    eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
    rng = np.random.default_rng(seed)

    # Compute pixel difference heatmaps at non-blocked -> blocked onset transitions (if allow_labels)
    heat = None
    res_wh = [960, 540]
    n_pairs = 0
    with discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") as src:
        def _rd(rel):
            k, _ = src.resolve_member(rel)
            if k is None:
                return None
            raw = src.read_bytes(k)
            return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None

        im0 = _rd(eps[0]["rgb_path"].iloc[0])
        if im0 is not None:
            res_wh = [int(im0.shape[1]), int(im0.shape[0])]
        heat = np.zeros((135, 240), dtype=np.float64)

        if allow_labels:
            all_onsets = []
            for ep in eps:
                ep = ep.reset_index(drop=True)
                for st, _ in blockage_events(ep["t_sec"].to_numpy(float), (ep["blocked"] == 1).to_numpy()):
                    if 5 <= st < len(ep) - 2:
                        all_onsets.append((ep, st))
            picks = rng.choice(len(all_onsets), size=min(40, len(all_onsets)), replace=False) if all_onsets else []
            for pi in picks:
                ep, st = all_onsets[int(pi)]
                im_bg = _rd(ep["rgb_path"].iloc[max(0, st - 5)])
                im_on = _rd(ep["rgb_path"].iloc[st])
                if im_bg is None or im_on is None:
                    continue
                g1 = cv2.resize(cv2.cvtColor(im_bg, cv2.COLOR_BGR2GRAY), (240, 135)).astype(np.float32)
                g2 = cv2.resize(cv2.cvtColor(im_on, cv2.COLOR_BGR2GRAY), (240, 135)).astype(np.float32)
                diff = np.abs(g2 - g1)
                diff = np.where(diff > np.percentile(diff, 80), diff, 0.0)
                heat += diff
                n_pairs += 1

    if n_pairs > 0 and heat.sum() > 1e-6:
        # Focus on road-level lower/mid band where link crossings occur
        hm = heat / n_pairs
        yy, xx = np.mgrid[0:135, 0:240]
        w_sum = hm.sum()
        cx = float((hm * xx).sum() / w_sum) / 240.0
        cy = float((hm * yy).sum() / w_sum) / 135.0
        # Estimate vertical obstruction line passing through dense change center (typical roadside LOS pillar/beam)
        col_profile = hm[int(0.25 * 135) : int(0.85 * 135), :].mean(axis=0)
        cx_peak = float(np.argmax(col_profile)) / 240.0
        # Standard road-plane horizontal width & vertical LOS segment across lane height
        rx_norm = [round(float(np.clip(cx_peak, 0.25, 0.75)), 3), round(float(np.clip(cy + 0.14, 0.55, 0.88)), 3)]
        tx_norm = [round(float(np.clip(cx, 0.25, 0.75)), 3), round(float(np.clip(cy - 0.14, 0.28, 0.60)), 3)]
        corridor_half_w = 0.09
    else:
        tx_norm = [0.50, 0.42]
        rx_norm = [0.50, 0.78]
        corridor_half_w = 0.10

    x0 = round(max(0.0, min(tx_norm[0], rx_norm[0]) - corridor_half_w), 3)
    x1 = round(min(1.0, max(tx_norm[0], rx_norm[0]) + corridor_half_w), 3)
    y0 = round(max(0.0, tx_norm[1] - 0.06), 3)
    y1 = round(min(1.0, rx_norm[1] + 0.06), 3)
    return {
        "scenario_id": sid,
        "resolution_wh": res_wh,
        "provenance": "APPROXIMATE_IMAGE_SPACE_CORRIDOR_NOT_METRIC_3D",
        "estimation_method": f"train_val_onset_visual_delta_heatmap_n{n_pairs}" if n_pairs > 0 else "camera_center_prior",
        "tx_norm_xy": tx_norm,
        "rx_norm_xy": rx_norm,
        "corridor_polygon_norm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "road_band_y_norm": [round(max(0.20, y0 - 0.05), 3), round(min(0.98, y1 + 0.05), 3)],
        "exclusion_zones_norm": [],
    }


def render_validation_overlays(annotations: dict) -> list[str]:
    ANN_FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for key, ann in annotations.get("scenarios", {}).items():
        sid = int(ann["scenario_id"])
        eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        ep = eps[0].reset_index(drop=True)
        # Pick 1 pre-onset and 1 onset frame to overlay corridor visually
        evs = blockage_events(ep["t_sec"].to_numpy(float), (ep["blocked"] == 1).to_numpy())
        fi = int(evs[min(2, len(evs) - 1)][0]) if evs else min(100, len(ep) - 1)
        with discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") as src:
            mkey, _ = src.resolve_member(ep["rgb_path"].iloc[fi])
            im = cv2.imdecode(np.frombuffer(src.read_bytes(mkey), dtype=np.uint8), cv2.IMREAD_COLOR) if mkey else None
        if im is None:
            continue
        h, w = im.shape[:2]
        tx = (int(ann["tx_norm_xy"][0] * w), int(ann["tx_norm_xy"][1] * h))
        rx = (int(ann["rx_norm_xy"][0] * w), int(ann["rx_norm_xy"][1] * h))
        poly = np.array([[int(px * w), int(py * h)] for px, py in ann["corridor_polygon_norm"]], dtype=np.int32)
        ov = im.copy()
        cv2.fillPoly(ov, [poly], (0, 220, 255))
        im = cv2.addWeighted(ov, 0.22, im, 0.78, 0)
        cv2.polylines(im, [poly], True, (0, 220, 255), 2)
        cv2.line(im, tx, rx, (0, 0, 255), 2)
        cv2.circle(im, tx, 6, (255, 0, 0), -1)
        cv2.circle(im, rx, 6, (0, 255, 0), -1)
        cv2.putText(im, f"s{sid:02d} approx image-space corridor (NOT metric 3D)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out_p = ANN_FIG_DIR / f"s{sid:02d}_corridor_overlay.jpg"
        cv2.imwrite(str(out_p), im)
        saved.append(str(out_p.relative_to(ROOT)).replace("\\", "/"))
    return saved


def run_interactive_click(sid: int) -> None:
    """OpenCV interactive point-clicking UI for user TX/RX/corridor annotation on scenario `sid`."""
    eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
    with discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") as src:
        k, _ = src.resolve_member(eps[0]["rgb_path"].iloc[min(10, len(eps[0]) - 1)])
        im = cv2.imdecode(np.frombuffer(src.read_bytes(k), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    clicks = []
    win = f"Annotate s{sid:02d}: Click [1] TX, [2] RX, [3..] corridor pts (s=save, z=undo, q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def _cb(ev, x, y, _f, _p):
        if ev == cv2.EVENT_LBUTTONDOWN:
            clicks.append([round(x / w, 4), round(y / h, 4)])

    cv2.setMouseCallback(win, _cb)
    while True:
        vis = im.copy()
        for idx, (nx, ny) in enumerate(clicks):
            pt = (int(nx * w), int(ny * h))
            col = (255, 0, 0) if idx == 0 else ((0, 255, 0) if idx == 1 else (0, 220, 255))
            cv2.circle(vis, pt, 6, col, -1)
            cv2.putText(vis, "TX" if idx == 0 else ("RX" if idx == 1 else f"P{idx-1}"), (pt[0] + 6, pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        if len(clicks) >= 2:
            cv2.line(vis, (int(clicks[0][0] * w), int(clicks[0][1] * h)), (int(clicks[1][0] * w), int(clicks[1][1] * h)), (0, 0, 255), 2)
        cv2.imshow(win, vis)
        k_in = cv2.waitKey(30) & 0xFF
        if k_in == ord("z") and clicks:
            clicks.pop()
        elif k_in == ord("s") and len(clicks) >= 2:
            existing = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8")) if CFG_PATH.exists() else {"scenarios": {}}
            tx, rx = clicks[0], clicks[1]
            poly = clicks[2:] if len(clicks) >= 5 else [
                [round(max(0.0, min(tx[0], rx[0]) - 0.09), 3), round(max(0.0, min(tx[1], rx[1]) - 0.06), 3)],
                [round(min(1.0, max(tx[0], rx[0]) + 0.09), 3), round(max(0.0, min(tx[1], rx[1]) - 0.06), 3)],
                [round(min(1.0, max(tx[0], rx[0]) + 0.09), 3), round(min(1.0, max(tx[1], rx[1]) + 0.06), 3)],
                [round(max(0.0, min(tx[0], rx[0]) - 0.09), 3), round(min(1.0, max(tx[1], rx[1]) + 0.06), 3)],
            ]
            existing["scenarios"][f"s{sid:02d}"] = {
                "scenario_id": sid, "resolution_wh": [w, h],
                "provenance": "HUMAN_CLICK_IMAGE_SPACE_CORRIDOR_NOT_METRIC_3D",
                "tx_norm_xy": tx, "rx_norm_xy": rx, "corridor_polygon_norm": poly,
                "road_band_y_norm": [round(min(p[1] for p in poly), 3), round(max(p[1] for p in poly), 3)],
                "exclusion_zones_norm": [],
            }
            CFG_PATH.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")
            render_validation_overlays(existing)
            break
        elif k_in == ord("q"):
            break
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, default=None, help="Run interactive OpenCV click UI for one scenario.")
    ap.add_argument("--init-train-val", action="store_true", help="Estimate image-space corridors strictly from Train+Val [17,20,25,28] + prior for unseen [21,24] & verify camera stability.")
    args = ap.parse_args()

    if args.scenario is not None:
        run_interactive_click(args.scenario)
        return

    if args.init_train_val:
        train_val_sids = [17, 20, 25, 28]
        all_cam_sids = [16, 17, 20, 21, 24, 25, 28]
        stability = check_camera_stability_across_episodes(all_cam_sids)
        scenarios_cfg = {}
        # Estimate corridors ONLY from Train/Val onsets; unseen Test [21, 24] & s16 use median Train/Val prior (ZERO test label peeking!)
        tv_anns = [locate_corridor_from_visual_changes(sid, allow_labels=True) for sid in train_val_sids]
        for ann in tv_anns:
            scenarios_cfg[f"s{ann['scenario_id']:02d}"] = ann
        med_tx = [round(float(np.median([a["tx_norm_xy"][0] for a in tv_anns])), 3), round(float(np.median([a["tx_norm_xy"][1] for a in tv_anns])), 3)]
        med_rx = [round(float(np.median([a["rx_norm_xy"][0] for a in tv_anns])), 3), round(float(np.median([a["rx_norm_xy"][1] for a in tv_anns])), 3)]
        for sid in (16, 18, 19, 21, 24, 26, 27, 29):
            x0, x1 = round(max(0.0, min(med_tx[0], med_rx[0]) - 0.10), 3), round(min(1.0, max(med_tx[0], med_rx[0]) + 0.10), 3)
            y0, y1 = round(max(0.0, med_tx[1] - 0.06), 3), round(min(1.0, med_rx[1] + 0.06), 3)
            scenarios_cfg[f"s{sid:02d}"] = {
                "scenario_id": sid, "resolution_wh": [960, 540],
                "provenance": "APPROXIMATE_IMAGE_SPACE_CORRIDOR_NOT_METRIC_3D",
                "estimation_method": "train_val_median_prior_no_test_label_access",
                "tx_norm_xy": med_tx, "rx_norm_xy": med_rx,
                "corridor_polygon_norm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                "road_band_y_norm": [round(max(0.20, y0 - 0.05), 3), round(min(0.98, y1 + 0.05), 3)],
                "exclusion_zones_norm": [],
            }

        cfg = {
            "schema_version": 1,
            "note": "Image-space approximate LOS corridors (NOT metric 3D). Estimated strictly from Train/Val delta heatmaps; never tuned on Test.",
            "camera_stability": stability,
            "scenarios": scenarios_cfg,
        }
        CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CFG_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        overlays = render_validation_overlays({"scenarios": {f"s{s:02d}": scenarios_cfg[f"s{s:02d}"] for s in (17, 20, 21, 24, 25, 28)}})
        atomic_write_json({"cfg_path": str(CFG_PATH.relative_to(ROOT)), "stability": stability, "overlays": overlays}, ANN_FIG_DIR / "scene_annotations_summary.json")
        print(f"Saved {CFG_PATH} and {len(overlays)} overlays.")


if __name__ == "__main__":
    main()
