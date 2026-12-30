"""Phase 0.3: Detailed Error Analysis of Saved Baseline Predictions (MM6 Gated-TCN Seed 0)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import discover_source
from geosense.decision.handoff import blockage_events

ROOT = Path(__file__).resolve().parents[1]
P22 = ROOT / "results/real_data/phase22/unified"
OUT_DIR = ROOT / "results/real_data/phase0"
EX_DIR = OUT_DIR / "error_examples"


def _compute_next_onset_lead(ep_df: pd.DataFrame) -> np.ndarray:
    t = ep_df["t_sec"].to_numpy(float)
    blk = (ep_df["blocked"] == 1).to_numpy()
    events = blockage_events(t, blk)
    lead = np.full(len(ep_df), np.nan, dtype=np.float64)
    for ev_idx, (st, _en) in enumerate(events):
        if st == 0:
            continue
        prev_end = events[ev_idx - 1][1] if ev_idx > 0 else -1
        t_onset = float(t[st])
        idx = np.arange(prev_end + 1, st)
        lead[idx] = t_onset - t[idx]
    return lead


def _render_examples(tag: str, rows_df: pd.DataFrame, raw_ep_map: dict[int, pd.DataFrame], out_path: Path) -> None:
    if len(rows_df) == 0:
        return
    tw, th = 200, 120
    cols = 5
    rows = int(np.ceil(len(rows_df) / cols))
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    sources = {sid: discover_source(sid, extracted_base=ROOT / "data/extracted", raw_base=ROOT / "data/raw") for sid in rows_df["sid"].unique()}
    try:
        for i, (_, r) in enumerate(rows_df.iterrows()):
            rr, cc = divmod(i, cols)
            sid = int(r["sid"])
            ep_idx = int(r["ep_idx"])
            f_idx = int(r["frame_idx"])
            raw_ep = raw_ep_map[(sid, ep_idx)]
            rel_p = raw_ep["rgb_path"].iloc[f_idx]
            key, _ = sources[sid].resolve_member(rel_p)
            if key is not None:
                im = cv2.imdecode(np.frombuffer(sources[sid].read_bytes(key), dtype=np.uint8), cv2.IMREAD_COLOR)
                thumb = cv2.resize(im, (tw, th)) if im is not None else np.zeros((th, tw, 3), np.uint8)
            else:
                thumb = np.zeros((th, tw, 3), np.uint8)
            cv2.rectangle(thumb, (0, 0), (tw, 30), (0, 0, 0), -1)
            cv2.putText(thumb, f"s{sid} f={f_idx} p={r['prob']:.2f} {r['day_night']}", (4, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(thumb, f"{r['obj_cls']} lt={r['lead_bucket']}", (4, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 230, 255), 1, cv2.LINE_AA)
            canvas[rr * th : (rr + 1) * th, cc * tw : (cc + 1) * tw] = thumb
    finally:
        for s in sources.values():
            s.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EX_DIR.mkdir(parents=True, exist_ok=True)
    uni_sum = json.loads((P22 / "phase22_unified_summary.json").read_text(encoding="utf-8"))
    run_info = uni_sum["champion_3seed_runs"][0]
    thr = float(run_info["val_thrs"][1])  # Val-tuned y_1 threshold
    z = np.load(P22 / "mm6_all_gated_tcn_d48_s0_test_preds.npz")
    te_eps = pd.read_pickle(ROOT / "data/splits/real_data/multimodal_6_scenarios_v2/test_episodes.pkl")

    # Also load raw un-normalized processed episodes for true luminance & object counts
    raw_ep_map = {}
    for sid in (21, 24):
        for ep_i, raw_ep in enumerate(pd.read_pickle(ROOT / f"data/processed/real_data/scenario{sid}_episodes.pkl")):
            raw_ep_map[(sid, ep_i)] = raw_ep.reset_index(drop=True)

    seq_to_raw = {}
    for ep in te_eps:
        seq = int(ep["seq"].iloc[0])
        sid = int(ep["scenario_id"].iloc[0])
        ep_num = int(ep["episode_num"].iloc[0]) if "episode_num" in ep else (seq % 1000)
        seq_to_raw[seq] = (sid, ep_num, ep.reset_index(drop=True))

    y_true = z["y_true"][:, 1]
    prob = z["probs"][:, 1]
    meta = z["meta"]
    valid = ~np.isnan(y_true)

    records = []
    # Precompute lead times per seq
    lead_map = {seq: _compute_next_onset_lead(ep) for seq, (_, _, ep) in seq_to_raw.items()}

    # Use raw brightness < 0.38 as dim/night-dusk vs >= 0.38 bright day (plus raw p25 check)
    for row_i in np.flatnonzero(valid):
        seq = int(meta[row_i, 0])
        f_idx = int(meta[row_i, 1])
        sid, ep_idx, ep = seq_to_raw[seq]
        raw_ep = raw_ep_map[(sid, ep_idx)]
        br = float(raw_ep["vis_brightness"].iloc[f_idx])
        p_cnt = float(raw_ep["yolo_person_cnt"].iloc[f_idx])
        v_cnt = float(raw_ep["yolo_veh_cnt"].iloc[f_idx])
        if p_cnt > 0 and v_cnt > 0:
            oc = "person+vehicle"
        elif p_cnt > 0:
            oc = "person_only"
        elif v_cnt > 0:
            oc = "vehicle_only"
        else:
            oc = "no_yolo_det"
        lt_val = float(lead_map[seq][f_idx])
        if not np.isfinite(lt_val):
            lb = "no_upcoming_event"
        elif lt_val <= 0.5:
            lb = "<0.5s"
        elif lt_val <= 1.0:
            lb = "0.5-1s"
        elif lt_val <= 2.0:
            lb = "1-2s"
        else:
            lb = ">2s"
        records.append({
            "sid": sid, "ep_idx": ep_idx, "frame_idx": f_idx,
            "y1": int(y_true[row_i]), "prob": float(prob[row_i]),
            "pred": int(prob[row_i] >= thr),
            "br_raw": br, "day_night": "dim_dusk_night(<0.40)" if br < 0.40 else "day(>=0.40)",
            "obj_cls": oc, "lead_s": lt_val if np.isfinite(lt_val) else None, "lead_bucket": lb,
        })

    df = pd.DataFrame(records)
    fn_df = df[(df["y1"] == 1) & (df["pred"] == 0)]
    fp_df = df[(df["y1"] == 0) & (df["pred"] == 1)]

    def _bd(sub, col):
        vc = sub[col].value_counts()
        tot = max(len(sub), 1)
        return {str(k): {"count": int(v), "pct": round(100.0 * float(v) / tot, 2)} for k, v in vc.items()}

    def _rate_by(col):
        out = {}
        for val, g in df.groupby(col):
            pos_g = g[g["y1"] == 1]
            neg_g = g[g["y1"] == 0]
            out[str(val)] = {
                "n": int(len(g)), "pos": int(len(pos_g)),
                "miss_rate_fn_over_pos": round(float((pos_g["pred"] == 0).mean()), 4) if len(pos_g) else None,
                "fp_rate_over_neg": round(float((neg_g["pred"] == 1).mean()), 4) if len(neg_g) else None,
            }
        return out

    rng = np.random.default_rng(42)
    fn_pick = fn_df.iloc[sorted(rng.choice(len(fn_df), size=min(30, len(fn_df)), replace=False))]
    fp_pick = fp_df.iloc[sorted(rng.choice(len(fp_df), size=min(30, len(fp_df)), replace=False))]
    _render_examples("MISS", fn_pick, raw_ep_map, EX_DIR / "misses_30.jpg")
    _render_examples("FA", fp_pick, raw_ep_map, EX_DIR / "false_alarms_30.jpg")

    summary = {
        "threshold": thr,
        "total_eval_rows": int(len(df)),
        "total_positives": int((df["y1"] == 1).sum()),
        "total_misses_fn": int(len(fn_df)),
        "total_false_alarms_fp": int(len(fp_df)),
        "misses_breakdown": {
            "by_scenario": _bd(fn_df, "sid"),
            "by_day_night": _bd(fn_df, "day_night"),
            "by_object_class": _bd(fn_df, "obj_cls"),
            "by_lead_bucket": _bd(fn_df, "lead_bucket"),
        },
        "false_alarms_breakdown": {
            "by_scenario": _bd(fp_df, "sid"),
            "by_day_night": _bd(fp_df, "day_night"),
            "by_object_class": _bd(fp_df, "obj_cls"),
            "by_lead_bucket": _bd(fp_df, "lead_bucket"),
        },
        "error_rates_by_group": {
            "by_scenario": _rate_by("sid"),
            "by_day_night": _rate_by("day_night"),
            "by_object_class": _rate_by("obj_cls"),
            "by_lead_bucket": _rate_by("lead_bucket"),
        },
        "sampled_30_misses": fn_pick.to_dict(orient="records"),
        "sampled_30_false_alarms": fp_pick.to_dict(orient="records"),
        "saved_sheets": ["results/real_data/phase0/error_examples/misses_30.jpg", "results/real_data/phase0/error_examples/false_alarms_30.jpg"],
    }
    atomic_write_json(summary, OUT_DIR / "error_analysis.json")
    print("Misses:", len(fn_df), "FA:", len(fp_df))
    print("By scenario rates:", summary["error_rates_by_group"]["by_scenario"])
    print("By object class rates:", summary["error_rates_by_group"]["by_object_class"])
    print("By lead bucket rates:", summary["error_rates_by_group"]["by_lead_bucket"])


if __name__ == "__main__":
    main()
