"""Phase 26 Phases 2, 3, 4 & History Sweep (1s/3s/5s) on Cached YOLOv8s Detections.

Executes strictly with Validation-only selection (`val=[20, 28]`):
- Phase 4.3: DeepSORT (`conf=0.20`, `conf=0.25`) vs ByteTrack (`conf=0.20`) on identical cached YOLOv8s detections.
- Phase 2.2/2.3 + Phase 3.2: All 7 trajectory architectures (`FrameSummaryGRU`, `PerObjectTemporalGRU`,
  `PerObjectCausalTCN`, `LightweightTrajTransformer`, `ObjectSetTemporalEncoder`,
  `GeomAwareTrajectoryTCN`, `GeomAwareMultiObjectFusion`) + no-bcs baseline.
- History sweep: 1s (`T=10`), 3s (`T=27`), 5s (`T=45`) on Val winner.
- Multi-seed confirmation (`seeds=0,1,2`) + paired block-bootstrap 95% CI vs Phase 24/22 baseline.
"""
from __future__ import annotations

import gc
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.los_geometry import (
    LOS_FRAME_COLS,
    OBJ_FEAT_COLS,
    extract_episode_los_tracks,
    load_link_corridors,
)
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.decision.handoff import HandoffConfig
from geosense.evaluation.blockage_metrics import (
    block_bootstrap_ci,
    classification_summary,
    event_level_handoff_summary,
    paired_block_bootstrap_diff,
    recall_at_fa_per_min,
    recall_by_lead_time,
    tune_threshold_val,
)
from geosense.experiments.ledger import append_ledger_row
from geosense.models.phase24_models import masked_bce_with_options
from geosense.models.trajectory_models import (
    FrameSummaryGRU,
    GeomAwareMultiObjectFusion,
    GeomAwareTrajectoryTCN,
    LightweightTrajTransformer,
    ObjectSetTemporalEncoder,
    PerObjectCausalTCN,
    PerObjectTemporalGRU,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
OBJ_CACHE = ROOT / "results/real_data/phase26/object_cache"
OUT_DIR = ROOT / "results/real_data/phase26/phase2_3_4"
LEDGER = ROOT / "results/experiment_ledger.csv"

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2_NOBCS = [c for c in (VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"])
                   if c not in ("vis_brightness", "vis_contrast", "vis_sharpness")]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]
MAX_TRACKS = 8


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _build_or_load_tracker_cache(tag: str, tracker_kind: str, conf_thr: float, corridors: dict) -> tuple[dict[int, dict], dict]:
    """Run tracker + causal LOS feature extraction per scenario on cached YOLOv8s detections."""
    per_scen = {}
    diag_summary = {}
    for sid in (17, 20, 21, 24, 25, 28):
        out_p = OBJ_CACHE / f"tracks_{tag}_s{sid}.npz"
        eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        if out_p.exists():
            z = np.load(out_p, allow_pickle=True)
            per_scen[sid] = {
                "obj": z["obj"], "los": z["los"], "tids": z["tids"],
            }
            diag_summary[f"s{sid}"] = json.loads(str(z["diag_json"]))
            continue

        det_z = np.load(OBJ_CACHE / f"dets_yolov8s_s{sid}.npz")
        dets = det_z["dets"].astype(np.float32)
        corr = corridors[sid]
        objs, loss, tidss, ep_diags = [], [], [], []
        pos = 0
        # Globally offset track_ids per episode so track IDs are globally unique across episodes
        tid_offset = 0
        for ep in eps:
            L = len(ep)
            ob, lf, ti, dg = extract_episode_los_tracks(
                dets[pos : pos + L], ep["t_sec"].to_numpy(float), corr,
                tracker_kind=tracker_kind, conf_thr=conf_thr, max_tracks=MAX_TRACKS,
            )
            ti_shift = np.where(ti >= 0, ti + tid_offset, -1)
            tid_offset += (int(ti.max()) + 10) if (ti >= 0).any() else 10
            objs.append(ob.astype(np.float16))
            loss.append(lf.astype(np.float32))
            tidss.append(ti_shift.astype(np.int32))
            ep_diags.append(dg)
            pos += L

        obj_cat = np.concatenate(objs, axis=0)
        los_cat = np.concatenate(loss, axis=0)
        tid_cat = np.concatenate(tidss, axis=0)
        agg_dg = {
            "n_frames": pos,
            "n_unique_tracks": sum(d["n_unique_tracks"] for d in ep_diags),
            "mean_track_len_frames": round(float(np.mean([d["mean_track_len_frames"] for d in ep_diags])), 2),
            "short_frag_le3_frac": round(float(np.mean([d["short_frag_le3_frac"] for d in ep_diags])), 4),
            "zero_track_frame_frac": round(float((obj_cat[:, 0, 0] < 0.5).mean()), 4),
        }
        buf = io.BytesIO()
        np.savez_compressed(buf, obj=obj_cat, los=los_cat, tids=tid_cat, diag_json=np.array(json.dumps(agg_dg)))
        atomic_write_bytes(buf.getvalue(), out_p)
        per_scen[sid] = {"obj": obj_cat, "los": los_cat, "tids": tid_cat}
        diag_summary[f"s{sid}"] = agg_dg
        print(f"  [TrackCache {tag} s{sid:02d}] tracks={agg_dg['n_unique_tracks']} len={agg_dg['mean_track_len_frames']} zero={agg_dg['zero_track_frame_frac']}", flush=True)
    return per_scen, diag_summary


def _prepare_mm6_dataset(tracker_cache: dict[int, dict]) -> tuple[dict, dict, dict, dict]:
    """Assemble flat episode-indexed tensors (low RAM) for Train [17,25], Val [20,28], Test [21,24]."""
    split_eps = {sp: pd.read_pickle(SPLIT_V2 / f"{sp}_episodes.pkl") for sp in ("train", "val", "test")}
    # Track exact slice of each scenario's concatenated raw processed episodes
    scen_offsets = {}
    for sid in (17, 20, 21, 24, 25, 28):
        raw_eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        off = 0
        for e_i, e in enumerate(raw_eps):
            scen_offsets[(sid, e_i)] = (off, off + len(e))
            off += len(e)

    # Fit train-only stats for LOS_FRAME_COLS
    los_tr_rows = []
    for ep in split_eps["train"]:
        sid = int(ep["scenario_id"].iloc[0])
        ei = int(ep["episode_num"].iloc[0]) if "episode_num" in ep else int(ep["seq"].iloc[0] % 1000)
        a, b = scen_offsets[(sid, ei)]
        los_tr_rows.append(tracker_cache[sid]["los"][a:b])
    los_tr_cat = np.concatenate(los_tr_rows, axis=0)
    los_mu = los_tr_cat.mean(axis=0)
    los_sd = np.maximum(los_tr_cat.std(axis=0), 1e-6)

    out = {}
    ep_meta = {}
    for sp, eps in split_eps.items():
        f_obj, f_tid, f_fr, f_vis, f_pwr, f_lid, f_av = [], [], [], [], [], [], []
        end_idx, y_l, seq_l = [], [], []
        ep_slices = []
        offset = 0
        for ep in eps:
            L = len(ep)
            sid = int(ep["scenario_id"].iloc[0])
            ei = int(ep["episode_num"].iloc[0]) if "episode_num" in ep else int(ep["seq"].iloc[0] % 1000)
            a, b = scen_offsets[(sid, ei)]
            assert b - a == L
            ob = tracker_cache[sid]["obj"][a:b]  # float16 (L, K, 27)
            ti = tracker_cache[sid]["tids"][a:b]
            ls = np.clip((tracker_cache[sid]["los"][a:b] - los_mu) / los_sd, -8.0, 8.0).astype(np.float32)

            xv = ep[VISION_V2_NOBCS].to_numpy(np.float32)
            xp = ep[POWER_V2].to_numpy(np.float32)
            xl = ep[LIDAR_FEATS].to_numpy(np.float32)
            cam_ok = ep["cam_ok"].to_numpy(np.float32)
            pwr_ok = ep["pwr_valid"].to_numpy(np.float32)
            lid_ok = ep["lid_ok"].to_numpy(np.float32)
            av = np.column_stack([cam_ok, pwr_ok, lid_ok]).astype(np.float32)
            fr = np.concatenate([xv * cam_ok[:, None], ls * cam_ok[:, None]], axis=1).astype(np.float32)

            f_obj.append(ob); f_tid.append(ti); f_fr.append(fr)
            f_vis.append(xv * cam_ok[:, None]); f_pwr.append(xp * pwr_ok[:, None]); f_lid.append(xl * lid_ok[:, None])
            f_av.append(av)

            ep_slices.append({
                "seq": int(ep["seq"].iloc[0]), "sid": sid, "offset": offset, "len": L,
                "t_sec": ep["t_sec"].to_numpy(np.float64), "blocked": (ep["blocked"].to_numpy() == 1),
            })
            # Valid onset windows at t_start >= 0 (will filter end_i >= offset + T_win - 1 dynamically per T_win)
            y = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
            blk = ep["blocked"].to_numpy()
            local_i = np.arange(L)
            # Mark per-row validity (end_idx filtering enforces >= T_win - 1)
            valid_row = (blk == 0) & ~np.isnan(y).all(axis=1)
            end_idx.append((offset + local_i[valid_row]).astype(np.int64))
            y_l.append(y[valid_row])
            seq_l.append(np.full(int(valid_row.sum()), int(ep["seq"].iloc[0]), dtype=np.int32))
            offset += L

        out[sp] = {
            "flat_obj": np.concatenate(f_obj), "flat_tid": np.concatenate(f_tid),
            "flat_fr": np.concatenate(f_fr), "flat_vis": np.concatenate(f_vis),
            "flat_pwr": np.concatenate(f_pwr), "flat_lid": np.concatenate(f_lid),
            "flat_av": np.concatenate(f_av), "all_end": np.concatenate(end_idx),
            "all_y": np.concatenate(y_l), "all_seq": np.concatenate(seq_l),
            "ep_slices": ep_slices,
        }
    return out["train"], out["val"], out["test"], {"los_mu": los_mu.tolist(), "los_sd": los_sd.tolist()}


def _filter_by_win(d: dict, T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep rows whose window `[end - T + 1 .. end]` stays strictly inside one episode."""
    keep_mask = np.zeros(len(d["all_end"]), dtype=bool)
    for es in d["ep_slices"]:
        lo = es["offset"] + T - 1
        hi = es["offset"] + es["len"]
        keep_mask |= (d["all_end"] >= lo) & (d["all_end"] < hi)
    return d["all_end"][keep_mask], d["all_y"][keep_mask], d["all_seq"][keep_mask]


def _gather_track_batch(d: dict, end_indices: np.ndarray, T: int, device: str, use_mods: bool = False):
    """Vectorized fast gather of track-ID-aligned `(B, T, K, 27)` & `(B, T, F)` tensors."""
    offs = np.arange(-(T - 1), 1, dtype=np.int64)
    wi = end_indices[:, None] + offs[None, :]  # (B, T)
    w_obj = d["flat_obj"][wi].astype(np.float32)  # (B, T, K, 27)
    w_tid = d["flat_tid"][wi]                      # (B, T, K)
    cur_tid = d["flat_tid"][end_indices]           # (B, K)

    # Vectorized slot alignment: match[b, t, k, s] = (w_tid[b, t, s] == cur_tid[b, k]) & (cur_tid[b, k] >= 0)
    match = (w_tid[:, :, None, :] == cur_tid[:, None, :, None]) & (cur_tid[:, None, :, None] >= 0)
    # Sum over source slots s (at most one slot matches any track_id) -> (B, T, K, 27)
    aligned = np.einsum("btks,btsf->btkf", match.astype(np.float32), w_obj)

    xb_obj = torch.as_tensor(aligned, dtype=torch.float32, device=device)
    xb_fr = torch.as_tensor(d["flat_fr"][wi], dtype=torch.float32, device=device)
    if not use_mods:
        return xb_obj, xb_fr
    x_mods = {
        "vision": torch.as_tensor(d["flat_vis"][wi], dtype=torch.float32, device=device),
        "power": torch.as_tensor(d["flat_pwr"][wi], dtype=torch.float32, device=device),
        "lidar_2d": torch.as_tensor(d["flat_lid"][wi], dtype=torch.float32, device=device),
    }
    av = torch.as_tensor(d["flat_av"][wi], dtype=torch.float32, device=device)
    return xb_obj, xb_fr, x_mods, av


def _train_eval_traj(
    name: str, ctor_fn, tr_d, va_d, te_d, T: int = 10, use_mods: bool = False,
    epochs: int = 14, bs: int = 256, lr: float = 1.2e-3, wd: float = 2e-4, seed: int = 0, device: str = "cuda",
) -> tuple[dict, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    _set_seed(seed)
    tr_end, tr_y, _ = _filter_by_win(tr_d, T)
    va_end, va_y, va_seq = _filter_by_win(va_d, T)
    te_end, te_y, te_seq = _filter_by_win(te_d, T)

    mdl = ctor_fn().to(device)
    pw = [float(np.clip(((~np.isnan(tr_y[:, h])).sum() - max(float(tr_y[~np.isnan(tr_y[:, h]), h].sum()), 1.0)) / max(float(tr_y[~np.isnan(tr_y[:, h]), h].sum()), 1.0), 1.0, 20.0)) for h in range(3)]
    pos_w = torch.tensor(pw, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    def _pred_all(d, ends):
        mdl.eval(); zs = []
        with torch.no_grad():
            for i in range(0, len(ends), 512):
                inps = _gather_track_batch(d, ends[i : i + 512], T, device, use_mods=use_mods)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(*inps).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    rng = np.random.default_rng(seed)
    best_ap, best_st, bad = -1.0, None, 0
    for ep_i in range(epochs):
        mdl.train()
        perm = rng.permutation(len(tr_end))
        for i in range(0, len(tr_end), bs):
            b_end = tr_end[perm[i : i + bs]]
            inps = _gather_track_batch(tr_d, b_end, T, device, use_mods=use_mods)
            yb = torch.as_tensor(tr_y[perm[i : i + bs]], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                loss = masked_bce_with_options(mdl(*inps), yb, pos_w)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        sched.step()
        zv = _pred_all(va_d, va_end)
        pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
        from sklearn.metrics import average_precision_score
        vap = float(np.mean([average_precision_score(va_y[~np.isnan(va_y[:, h]), h].astype(int), pv[~np.isnan(va_y[:, h]), h]) for h in range(3)]))
        if vap > best_ap:
            best_ap = vap; best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= 4:
                break

    if best_st:
        mdl.load_state_dict(best_st)
    zv = _pred_all(va_d, va_end)
    a, b = [], []
    for h in range(3):
        mv = ~np.isnan(va_y[:, h])
        lr_c = LogisticRegression(C=1e4).fit(zv[mv, h : h + 1], va_y[mv, h].astype(int))
        a.append(float(lr_c.coef_[0, 0])); b.append(float(lr_c.intercept_[0]))
    cal = {"a": a, "b": b}
    def _pl(z): return 1.0 / (1.0 + np.exp(-np.clip(z * np.asarray(cal["a"]) + np.asarray(cal["b"]), -40.0, 40.0)))

    pv_cal = _pl(zv)
    thrs = [tune_threshold_val(va_y[:, h], pv_cal[:, h]) for h in range(3)]
    pt_cal = _pl(_pred_all(te_d, te_end))

    val_met = {hc: classification_summary(va_y[:, h], pv_cal[:, h], thrs[h]) for h, hc in enumerate(REAL_HORIZON_COLS)}
    te_met = {hc: classification_summary(te_y[:, h], pt_cal[:, h], thrs[h]) for h, hc in enumerate(REAL_HORIZON_COLS)}
    val_mean = round(float(np.mean([val_met[hc]["pr_auc"] for hc in REAL_HORIZON_COLS])), 4)

    # Full lead-time & handoff evaluation (FA/min & <0.5 / 0.5-1 / 1-2s buckets)
    ho_va, ho_te, lt_te = [], [], []
    for sp_d, sp_end, sp_p, ho_out, lt_out in ((va_d, va_end, pv_cal, ho_va, None), (te_d, te_end, pt_cal, ho_te, lt_te)):
        for es in sp_d["ep_slices"]:
            lo, hi = es["offset"], es["offset"] + es["len"]
            m = (sp_end >= lo) & (sp_end < hi)
            risk = np.zeros(es["len"], dtype=np.float64)
            em = np.zeros(es["len"], dtype=bool)
            loc = sp_end[m] - lo
            risk[loc] = sp_p[m].max(axis=1)
            risk[es["blocked"]] = 0.0
            em[loc] = True
            ho_out.append((es["t_sec"], risk, es["blocked"]))
            if lt_out is not None:
                lt_out.append((es["t_sec"], es["blocked"], risk, em))

    # Tune operational risk threshold strictly on Val
    best_red, thr_ho = -1e9, 0.5
    for thr_cand in np.arange(0.20, 0.90, 0.05):
        ho_v = event_level_handoff_summary(ho_va, HandoffConfig(risk_threshold=float(thr_cand)))
        # Maximize detection_rate weighted against false alarms? Use Val outage reduction via simulate_handoff
        # Using success*0.5 - false_alarms*0.01 approx or outage_reduction_pct
        red = ho_v["outage_reduction_pct"]
        if red > best_red:
            best_red, thr_ho = red, float(thr_cand)

    fa_res = recall_at_fa_per_min(te_y[:, 1], pt_cal[:, 1], ho_te, targets_fa_per_min=(2.0, 6.0), thr_grid=np.round(np.linspace(0.10, 0.96, 18), 3))
    lt_res = recall_by_lead_time(lt_te, threshold=thr_ho, buckets=((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)))
    lt_3b = recall_by_lead_time(lt_te, threshold=thr_ho, buckets=((0.0, 0.5), (0.5, 1.0), (1.0, 2.0)))
    ho_sum = event_level_handoff_summary(ho_te, HandoffConfig(risk_threshold=thr_ho))
    ci_y1 = block_bootstrap_ci(te_y[:, 1], pt_cal[:, 1], episode_ids=te_seq, n_blocks=20, n_boot=300, seed=42)

    ckpt_p = OUT_DIR / f"{name}_T{T}_s{seed}.pt"
    buf = io.BytesIO(); torch.save({"best_model": best_st, "calibration": cal, "val_thrs": thrs, "thr_ho": thr_ho}, buf)
    atomic_write_bytes(buf.getvalue(), ckpt_p)

    rec = {
        "name": name, "T": T, "seed": seed, "val_mean_pr": val_mean, "val_y1_pr": val_met["y_1"]["pr_auc"],
        "val_metrics": val_met, "test_metrics": te_met, "test_y1_ci95": ci_y1,
        "recall_at_fa": fa_res, "lead_time_4b": lt_res, "lead_time_3b": lt_3b,
        "handoff_test": ho_sum, "val_handoff_thr": round(thr_ho, 2),
        "ckpt": str(ckpt_p.relative_to(ROOT)).replace("\\", "/"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    append_ledger_row(
        LEDGER, f"p26_p234_{name}_T{T}_s{seed}", {"name": name, "T": T, "use_mods": use_mods}, seed, "mm6_v2",
        {"val_y1_pr": rec["val_y1_pr"], "test_y05_pr": te_met["y_0.5"]["pr_auc"], "test_y1_pr": te_met["y_1"]["pr_auc"], "test_y2_pr": te_met["y_2"]["pr_auc"]},
        notes=f"Phase 26 Phase 2/3/4 experiment ({name}, T={T})", repo_root=ROOT,
    )
    return rec, pv_cal[:, 1], pt_cal[:, 1]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corridors = load_link_corridors(ROOT / "configs/link_annotations.yaml")

    # 1. Phase 4.3: Tracker Comparison on identical cached YOLOv8s detections
    print("=== PHASE 4.3: TRACKER EXTRACTION & COMPARISON ===", flush=True)
    tracker_caches = {}
    tracker_diags = {}
    for tag, tk, cf in (("ds20", "deepsort", 0.20), ("ds25", "deepsort", 0.25), ("bt20", "bytetrack", 0.20)):
        tc, dg = _build_or_load_tracker_cache(tag, tk, cf, corridors)
        tracker_caches[tag] = tc
        tracker_diags[tag] = dg

    f_obj = len(OBJ_FEAT_COLS)
    f_fr = len(VISION_V2_NOBCS) + len(LOS_FRAME_COLS)

    trk_bench = {}
    for tag in ("ds20", "ds25", "bt20"):
        tr_d, va_d, te_d, _ = _prepare_mm6_dataset(tracker_caches[tag])
        r, _, _ = _train_eval_traj(f"trk_cmp_{tag}", lambda: GeomAwareTrajectoryTCN(f_obj, f_fr, d=48), tr_d, va_d, te_d, T=10, seed=0, device=device)
        trk_bench[tag] = r
        print(f"  [Tracker {tag}] Val(mean={r['val_mean_pr']:.4f}, y1={r['val_y1_pr']:.4f}) | Test(y05={r['test_metrics']['y_0.5']['pr_auc']:.4f}, y1={r['test_metrics']['y_1']['pr_auc']:.4f}, y2={r['test_metrics']['y_2']['pr_auc']:.4f})", flush=True)
        del tr_d, va_d, te_d; gc.collect()

    best_trk_tag = max(trk_bench, key=lambda k: (trk_bench[k]["val_mean_pr"], trk_bench[k]["val_y1_pr"]))
    print(f">>> Phase 4.3 Validation Winner Tracker: {best_trk_tag} <<<", flush=True)
    tr_d, va_d, te_d, los_stats = _prepare_mm6_dataset(tracker_caches[best_trk_tag])
    mod_dims = {"vision": len(VISION_V2_NOBCS), "power": len(POWER_V2), "lidar_2d": len(LIDAR_FEATS)}

    # 2. Phase 3.2: All 7 Trajectory Model Designs (Seed 0 Val Screening)
    print("\n=== PHASE 3.2: 7 TRAJECTORY MODEL DESIGNS (T=10) ===", flush=True)
    specs = [
        ("1_frame_summary_gru", False, lambda: FrameSummaryGRU(f_fr, d=48)),
        ("2_per_obj_gru", False, lambda: PerObjectTemporalGRU(f_obj, f_fr, d=48)),
        ("3_per_obj_causal_tcn", False, lambda: PerObjectCausalTCN(f_obj, f_fr, d=48)),
        ("4_traj_transformer", False, lambda: LightweightTrajTransformer(f_obj, f_fr, d=48)),
        ("5_object_set_temporal", False, lambda: ObjectSetTemporalEncoder(f_obj, f_fr, d=48)),
        ("6_geom_aware_traj_tcn", False, lambda: GeomAwareTrajectoryTCN(f_obj, f_fr, d=48)),
        ("7_geom_multi_obj_fusion", True, lambda: GeomAwareMultiObjectFusion(f_obj, f_fr, mod_dims, d=48)),
    ]
    arch_runs = {}
    val_preds, te_preds = {}, {}
    for mname, umod, ctor in specs:
        r, pv, pt = _train_eval_traj(mname, ctor, tr_d, va_d, te_d, T=10, use_mods=umod, seed=0, device=device)
        arch_runs[mname] = r; val_preds[mname] = pv; te_preds[mname] = pt
        lt = r["lead_time_3b"]
        print(f"  [{mname:25s}] Val(mean={r['val_mean_pr']:.4f}, y1={r['val_y1_pr']:.4f}) | "
              f"Test(y05={r['test_metrics']['y_0.5']['pr_auc']:.4f}, y1={r['test_metrics']['y_1']['pr_auc']:.4f}, y2={r['test_metrics']['y_2']['pr_auc']:.4f}) | "
              f"FA<=2={r['recall_at_fa']['fa_le_2_per_min']['frame_recall']:.3f} LT={lt['<0.5s']['frame_recall']}/{lt['0.5-1s']['frame_recall']}/{lt['1-2s']['frame_recall']} [{r['elapsed_s']}s]", flush=True)

    # 3. History Sweep (1s -> T=10, 3s -> T=27, 5s -> T=45) on top single-branch & fusion models
    print("\n=== HISTORY LENGTH SWEEP (1s / 3s / 5s) ===", flush=True)
    hist_runs = {}
    for T_len in (10, 27, 45):
        for mname, umod, ctor in (
            ("6_geom_aware_traj_tcn", False, lambda: GeomAwareTrajectoryTCN(f_obj, f_fr, d=48)),
            ("7_geom_multi_obj_fusion", True, lambda: GeomAwareMultiObjectFusion(f_obj, f_fr, mod_dims, d=48)),
        ):
            r, _, _ = _train_eval_traj(f"hist_{mname}", ctor, tr_d, va_d, te_d, T=T_len, use_mods=umod, seed=0, device=device)
            hist_runs[f"{mname}_T{T_len}"] = r
            lt = r["lead_time_3b"]
            print(f"  [{mname:25s} T={T_len:2d}] Val_mean={r['val_mean_pr']:.4f} | Test y1={r['test_metrics']['y_1']['pr_auc']:.4f} y2={r['test_metrics']['y_2']['pr_auc']:.4f} | LT={lt['<0.5s']['frame_recall']}/{lt['0.5-1s']['frame_recall']}/{lt['1-2s']['frame_recall']}", flush=True)

    # 4. 3-Seed Confirmation & Paired Bootstrap CI for Val Winner(s)
    print("\n=== 3-SEED CONFIRMATION (VAL WINNERS) ===", flush=True)
    # Pick best T for fusion & best T for trajectory-only strictly on Val mean PR-AUC
    best_traj_key = max([k for k in hist_runs if "6_geom" in k], key=lambda k: (hist_runs[k]["val_mean_pr"], hist_runs[k]["val_y1_pr"]))
    best_fus_key = max([k for k in hist_runs if "7_geom" in k], key=lambda k: (hist_runs[k]["val_mean_pr"], hist_runs[k]["val_y1_pr"]))
    best_traj_T = hist_runs[best_traj_key]["T"]
    best_fus_T = hist_runs[best_fus_key]["T"]

    multiseed = {}
    for mname, umod, ctor, use_T in (
        ("6_geom_aware_traj_tcn", False, lambda: GeomAwareTrajectoryTCN(f_obj, f_fr, d=48), best_traj_T),
        ("7_geom_multi_obj_fusion", True, lambda: GeomAwareMultiObjectFusion(f_obj, f_fr, mod_dims, d=48), best_fus_T),
        ("1_frame_summary_gru", False, lambda: FrameSummaryGRU(f_fr, d=48), 10),
    ):
        runs = []
        pv_list, pt_list = [], []
        for sd in (0, 1, 2):
            r, pv, pt = _train_eval_traj(f"ms_{mname}", ctor, tr_d, va_d, te_d, T=use_T, use_mods=umod, seed=sd, device=device)
            runs.append(r); pv_list.append(pv); pt_list.append(pt)
        _, va_y, va_seq = _filter_by_win(va_d, use_T)
        _, te_y, te_seq = _filter_by_win(te_d, use_T)
        multiseed[mname] = {
            "T": use_T, "runs": runs,
            "val_y1_mean": round(float(np.mean([r["val_y1_pr"] for r in runs])), 4),
            "val_y1_std": round(float(np.std([r["val_y1_pr"] for r in runs])), 4),
            "y05_mean": round(float(np.mean([r["test_metrics"]["y_0.5"]["pr_auc"] for r in runs])), 4),
            "y1_mean": round(float(np.mean([r["test_metrics"]["y_1"]["pr_auc"] for r in runs])), 4),
            "y1_std": round(float(np.std([r["test_metrics"]["y_1"]["pr_auc"] for r in runs])), 4),
            "y2_mean": round(float(np.mean([r["test_metrics"]["y_2"]["pr_auc"] for r in runs])), 4),
            "lt_lt05_mean": round(float(np.mean([r["lead_time_3b"]["<0.5s"]["frame_recall"] for r in runs])), 4),
            "lt_05_1_mean": round(float(np.mean([r["lead_time_3b"]["0.5-1s"]["frame_recall"] for r in runs])), 4),
            "lt_1_2_mean": round(float(np.mean([r["lead_time_3b"]["1-2s"]["frame_recall"] for r in runs])), 4),
            "ensemble_probs_val_y1": pv_list, "ensemble_probs_test_y1": pt_list,
        }
        print(f"  [3-Seed {mname} T={use_T}] Val_y1={multiseed[mname]['val_y1_mean']}±{multiseed[mname]['val_y1_std']} | "
              f"Test y05={multiseed[mname]['y05_mean']} y1={multiseed[mname]['y1_mean']}±{multiseed[mname]['y1_std']} y2={multiseed[mname]['y2_mean']} | "
              f"LT={multiseed[mname]['lt_lt05_mean']}/{multiseed[mname]['lt_05_1_mean']}/{multiseed[mname]['lt_1_2_mean']}", flush=True)

    # Paired CI: Fusion(best_fus_T=10 matched) vs 1_frame_summary_gru & vs P22 mm6_all_gated_tcn_d48 (on T=10 aligned rows!)
    p22_z = [np.load(ROOT / f"results/real_data/phase22/unified/mm6_all_gated_tcn_d48_s{s}_test_preds.npz")["probs"][:, 1] for s in (0, 1, 2)]
    p22_mean = np.mean(p22_z, axis=0)
    _, te_y10, te_seq10 = _filter_by_win(te_d, 10)
    paired_vs_p22 = paired_block_bootstrap_diff(
        te_y10[:, 1], te_preds["7_geom_multi_obj_fusion"], p22_mean, episode_ids=te_seq10, n_blocks=20, n_boot=400, seed=42,
    ) if len(te_y10) == len(p22_mean) else {"note": f"len mismatch {len(te_y10)} vs {len(p22_mean)}"}
    paired_traj_vs_frame = paired_block_bootstrap_diff(
        te_y10[:, 1], te_preds["6_geom_aware_traj_tcn"], te_preds["1_frame_summary_gru"], episode_ids=te_seq10, n_blocks=20, n_boot=400, seed=42,
    )

    # Strip heavy probability arrays before JSON serialization
    for v in multiseed.values():
        v.pop("ensemble_probs_val_y1", None); v.pop("ensemble_probs_test_y1", None)

    summary = {
        "best_tracker_tag": best_trk_tag,
        "tracker_diags": tracker_diags,
        "tracker_downstream_bench": trk_bench,
        "los_norm_stats": los_stats,
        "arch_7_seed0": arch_runs,
        "history_sweep": hist_runs,
        "multiseed": multiseed,
        "paired_ci_7fus_T10_vs_p22_mm6": paired_vs_p22,
        "paired_ci_6geom_T10_vs_1frame_gru": paired_traj_vs_frame,
    }
    atomic_write_json(summary, OUT_DIR / "phase2_3_4_results.json")
    print(f"Saved {OUT_DIR / 'phase2_3_4_results.json'}")


if __name__ == "__main__":
    main()
