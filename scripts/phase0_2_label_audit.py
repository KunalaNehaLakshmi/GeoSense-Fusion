"""Phase 0.2: Label vs Received-Power Onset Audit + -2s..+1s Visual Montages across ALL 12 Scenarios."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import BLOCKAGE_SCENARIOS, discover_source
from geosense.decision.handoff import blockage_events

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
OUT_DIR = ROOT / "results/real_data/phase0"
MONTAGE_DIR = OUT_DIR / "label_audit_montages"


def _detect_power_drop_onset(
    pwr: np.ndarray,
    t_sec: np.ndarray,
    has_ts: bool,
    onset_idx: int,
    fallback_dt: float = 0.11,
) -> tuple[int | None, float | None, float]:
    """Find first frame inside [-2s, +1s] around onset_idx where pwr_max drops >= 50% of local depth."""
    if has_ts and np.isfinite(t_sec[onset_idx]):
        t0 = float(t_sec[onset_idx])
        i_lo = int(np.searchsorted(t_sec, t0 - 2.0, side="left"))
        i_hi = int(np.searchsorted(t_sec, t0 + 1.0, side="right")) - 1
        i_pre_hi = int(np.searchsorted(t_sec, t0 - 0.8, side="right"))
    else:
        n_back = int(round(2.0 / fallback_dt))
        n_fwd = int(round(1.0 / fallback_dt))
        i_lo = max(0, onset_idx - n_back)
        i_hi = min(len(pwr) - 1, onset_idx + n_fwd)
        i_pre_hi = max(i_lo + 2, onset_idx - int(round(0.8 / fallback_dt)))

    if i_hi - i_lo < 4:
        return None, None, 0.0
    pre_seg = pwr[i_lo : max(i_lo + 2, i_pre_hi)]
    pre_seg = pre_seg[np.isfinite(pre_seg)]
    win_seg = pwr[i_lo : i_hi + 1]
    if len(pre_seg) < 2 or not np.isfinite(win_seg).any():
        return None, None, 0.0

    p_pre = float(np.median(pre_seg))
    p_min = float(np.nanmin(win_seg[max(0, onset_idx - i_lo - 4) :])) if (i_hi - i_lo) > 4 else float(np.nanmin(win_seg))
    depth = p_pre - p_min
    pre_mad = float(np.median(np.abs(pre_seg - p_pre))) + 1e-9
    # Significant power drop criterion: depth >= 15% of p_pre (or >= 4*pre_mad when >0)
    if p_pre <= 1e-9 or depth < max(0.15 * p_pre, 3.0 * pre_mad):
        return None, None, round(depth / max(p_pre, 1e-9), 4)

    thr = p_pre - 0.50 * depth
    # Search from -1.5s to +1.0s
    search_start = max(i_lo, onset_idx - (int(round(1.5 / fallback_dt)) if not has_ts else max(1, onset_idx - i_pre_hi)))
    hits = np.flatnonzero(pwr[search_start : i_hi + 1] <= thr)
    if len(hits) == 0:
        return None, None, round(depth / max(p_pre, 1e-9), 4)
    p_idx = int(search_start + hits[0])
    dfrm = p_idx - onset_idx
    if has_ts and np.isfinite(t_sec[p_idx]) and np.isfinite(t_sec[onset_idx]):
        dt_s = float(t_sec[p_idx] - t_sec[onset_idx])
    else:
        dt_s = float(dfrm * fallback_dt)
    return dfrm, dt_s, round(depth / max(p_pre, 1e-9), 4)


def _render_montage_sheet(
    sid: int,
    sampled: list[tuple[int, pd.DataFrame, int]],
    src,
    out_path: Path,
) -> None:
    """Save contact sheet of up to 50 sampled onsets (-2s to +1s, 6 key offsets) with power+label overlay."""
    rel_offs_s = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0]
    tw, th = 160, 96
    cols = len(rel_offs_s)
    rows = len(sampled)
    if rows == 0:
        return
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for r_idx, (ev_num, ep_df, onset_i) in enumerate(sampled):
        has_ts = bool(ep_df["has_timestamp"].iloc[0])
        t_arr = ep_df["t_sec"].to_numpy(float)
        pwr = ep_df["pwr_max"].to_numpy(float)
        blk = ep_df["blocked"].to_numpy(float)
        rgb_paths = ep_df["rgb_path"].tolist()
        p_med = max(float(np.nanmedian(pwr[max(0, onset_i - 20) : onset_i])) if onset_i > 0 else float(np.nanmax(pwr)), 1e-9)

        for c_idx, off_s in enumerate(rel_offs_s):
            if has_ts and np.isfinite(t_arr[onset_i]):
                f_i = int(np.clip(np.argmin(np.abs(t_arr - (t_arr[onset_i] + off_s))), 0, len(ep_df) - 1))
            else:
                f_i = int(np.clip(onset_i + int(round(off_s / 0.11)), 0, len(ep_df) - 1))
            key, _ = src.resolve_member(rgb_paths[f_i])
            if key is not None:
                raw = np.frombuffer(src.read_bytes(key), dtype=np.uint8)
                im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                thumb = cv2.resize(im, (tw, th)) if im is not None else np.zeros((th, tw, 3), np.uint8)
            else:
                thumb = np.zeros((th, tw, 3), np.uint8)
            is_b = int(blk[f_i] == 1)
            pr = pwr[f_i] / p_med if np.isfinite(pwr[f_i]) else 0.0
            color = (40, 40, 235) if is_b else (40, 200, 40)
            cv2.rectangle(thumb, (0, 0), (tw - 1, th - 1), color, 2 if off_s == 0.0 else 1)
            cv2.rectangle(thumb, (0, 0), (tw, 20), (0, 0, 0), -1)
            cv2.putText(thumb, f"e{ev_num} {off_s:+.1f}s B={is_b} P={pr:.2f}", (3, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
            sheet[r_idx * th : (r_idx + 1) * th, c_idx * tw : (c_idx + 1) * tw] = thumb

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def main() -> None:
    MONTAGE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    results = {}

    for sid in BLOCKAGE_SCENARIOS:
        eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        onsets = []
        for ep_i, ep in enumerate(eps):
            t_arr = ep["t_sec"].to_numpy(float)
            blk = (ep["blocked"] == 1).to_numpy()
            evs = blockage_events(t_arr, blk)
            for st, _en in evs:
                if st >= 3 and st < len(ep) - 2:
                    onsets.append((ep_i, ep, int(st)))

        n_avail = len(onsets)
        n_pick = min(50, n_avail)
        pick_idx = sorted(rng.choice(n_avail, size=n_pick, replace=False).tolist()) if n_pick > 0 else []
        sampled = [(k, onsets[idx][1], onsets[idx][2]) for k, idx in enumerate(pick_idx)]

        # Measure offset on BOTH the 50 sampled events AND all non-censored events for exact stats
        def _measure(ev_list):
            dts, dfrms, depths = [], [], []
            no_drop = 0
            for _, ep_df, st in ev_list:
                has_ts = bool(ep_df["has_timestamp"].iloc[0])
                t_arr = ep_df["t_sec"].to_numpy(float)
                pwr = ep_df["pwr_max"].to_numpy(float)
                dfrm, dt_s, dep = _detect_power_drop_onset(pwr, t_arr, has_ts, st)
                depths.append(dep)
                if dt_s is None:
                    no_drop += 1
                else:
                    dts.append(dt_s)
                    dfrms.append(dfrm)
            return {
                "n_checked": len(ev_list),
                "n_with_clear_pwr_drop": len(dts),
                "no_clear_drop_frac": round(no_drop / max(len(ev_list), 1), 4),
                "median_rel_drop_depth": round(float(np.median(depths)), 4) if depths else 0.0,
                "offset_s_p10": round(float(np.percentile(dts, 10)), 4) if dts else None,
                "offset_s_median": round(float(np.median(dts)), 4) if dts else None,
                "offset_s_mean": round(float(np.mean(dts)), 4) if dts else None,
                "offset_s_p90": round(float(np.percentile(dts, 90)), 4) if dts else None,
                "offset_frames_median": round(float(np.median(dfrms)), 2) if dfrms else None,
                "offset_frames_iqr": [round(float(np.percentile(dfrms, 25)), 2), round(float(np.percentile(dfrms, 75)), 2)] if dfrms else None,
            }

        stats_50 = _measure(sampled)
        stats_all = _measure(onsets)

        # Save 2 contact sheets (25 events each) covering all 50 sampled events (-2s..+1s)
        sheet_paths = []
        with discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") as src:
            for part_i, chunk_start in enumerate(range(0, len(sampled), 25)):
                sp = MONTAGE_DIR / f"s{sid:02d}_onsets_part{part_i + 1}.jpg"
                _render_montage_sheet(sid, sampled[chunk_start : chunk_start + 25], src, sp)
                sheet_paths.append(str(sp.relative_to(ROOT)).replace("\\", "/"))

        results[f"s{sid:02d}"] = {
            "has_timestamp": bool(eps[0]["has_timestamp"].iloc[0]),
            "total_non_censored_events": n_avail,
            "sampled_50_stats": stats_50,
            "all_events_stats": stats_all,
            "montage_sheets": sheet_paths,
        }
        print(f"s{sid:02d}: n_ev={n_avail:4d} (sampled={n_pick}) | drop_det={stats_all['n_with_clear_pwr_drop']}/{n_avail} "
              f"| offset_s med={stats_all['offset_s_median']} [{stats_all['offset_s_p10']}, {stats_all['offset_s_p90']}] "
              f"| frames med={stats_all['offset_frames_median']} IQR={stats_all['offset_frames_iqr']}", flush=True)

    atomic_write_json(results, OUT_DIR / "label_audit.json")
    print(f"Saved {OUT_DIR / 'label_audit.json'}")


if __name__ == "__main__":
    main()
