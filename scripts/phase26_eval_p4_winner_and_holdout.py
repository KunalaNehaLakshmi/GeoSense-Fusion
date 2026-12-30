"""Evaluate frozen Phase 4 Validation champion (ms_7_geom_multi_obj_fusion T=27) on MM6 Test
(3-seed ensemble + paired bootstrap vs P22/P25) AND run one-shot zero-leakage evaluation on
unburned locked holdout [18, 29] across frozen Phase 4 & Phase 11 ensembles.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.los_geometry import (
    LOS_FRAME_COLS,
    OBJ_FEAT_COLS,
    enrich_yolo_trk_from_dets,
    extract_episode_los_tracks,
    load_link_corridors,
)
from geosense.data.phase24_features import compute_episode_dt_s
from geosense.data.phase26_power_lidar import (
    LIDAR_TEMP_EXTRA_COLS,
    POWER64_P26_COLS,
    compute_causal_lidar_temporal_features,
    compute_causal_power64_p26,
    load_lidar2d_cache_map,
)
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS, apply_norm_stats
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
from geosense.models.trajectory_models import GeomAwareMultiObjectFusion, GeomAwareTrajectoryTCN
from geosense.perception.detector import Detection
from geosense.perception.tracking import DeepSORTTracker

# Also import UnifiedGeomTrajFusion & add_causal_v2_features cleanly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from engineer_and_select_features import POWER_FEATS_EXTRA, QUALITY_FEATS, VISION_FEATS_EXTRA, add_causal_v2_features
from phase26_phase9_to_12_suite import _apply_platt

PROC = ROOT / "data/processed/real_data"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
P234_DIR = ROOT / "results/real_data/phase26/phase2_3_4"
P912_DIR = ROOT / "results/real_data/phase26/phase9_to_12"
OBJ_CACHE = ROOT / "results/real_data/phase26/object_cache"
L2D_CACHE = ROOT / "data/features/real_data/lidar2d_cache"
LEDGER = ROOT / "results/experiment_ledger.csv"

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2_NOBCS = [
    c for c in (VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"])
    if c not in ("vis_brightness", "vis_contrast", "vis_sharpness")
]


def _prepare_p4_eval_split(sids: list[int], raw_eps_override: list[pd.DataFrame] | None, los_mu: np.ndarray, los_sd: np.ndarray, corridors: dict, T: int = 27) -> dict:
    """Prepare exact Phase 4 tensor layout for either SPLIT_V2 val/test OR freshly enriched locked holdout."""
    norm_stats_v2 = json.loads((SPLIT_V2 / "norm_stats_v2.json").read_text(encoding="utf-8"))
    feat_groups_v2 = {"power": POWER_FEATS + POWER_FEATS_EXTRA, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "vision": VISION_FEATS + VISION_FEATS_EXTRA, "quality": QUALITY_FEATS}
    avail_v2 = {"power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "vision": "cam_ok", "quality": None}

    det_cache = {sid: np.load(OBJ_CACHE / f"dets_yolov8s_s{sid}.npz")["dets"].astype(np.float32) for sid in sids}
    # If evaluating SPLIT_V2 val/test directly, use cached tracks_ds20_s{sid}.npz and norm_eps directly
    use_v2_cache = raw_eps_override is None
    if use_v2_cache:
        eps_by_sid = {}
        trk_cache = {}
        for sid in sids:
            z = np.load(OBJ_CACHE / f"tracks_ds20_s{sid}.npz", allow_pickle=True)
            trk_cache[sid] = {"obj": z["obj"], "los": z["los"], "tids": z["tids"]}
            raw_eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
            off = 0
            for ei, e in enumerate(raw_eps):
                eps_by_sid[(sid, ei)] = (off, off + len(e))
                off += len(e)
        eps = [ep for ep in pd.read_pickle(SPLIT_V2 / f"{'val' if sids==[20,28] else 'test'}_episodes.pkl") if int(ep["scenario_id"].iloc[0]) in sids]
    else:
        eps = []
        trk_by_ep = {}
        for sid in sids:
            raw_eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
            dets = det_cache[sid]
            pos = 0
            for ep in raw_eps:
                L = len(ep)
                ob, lf, ti, _ = extract_episode_los_tracks(dets[pos : pos + L], ep["t_sec"].to_numpy(np.float64), corridors[sid], tracker_kind="deepsort", conf_thr=0.20, max_tracks=8)
                ep_v1 = enrich_yolo_trk_from_dets(ep, dets[pos : pos + L])
                ep_v2 = add_causal_v2_features(ep_v1)
                ep_norm = apply_norm_stats([ep_v2], norm_stats_v2, feat_groups_v2, avail_v2)[0]
                eps.append(ep_norm)
                trk_by_ep[id(ep_norm)] = (ob.astype(np.float16), lf.astype(np.float32), np.where(ti >= 0, ti, -1).astype(np.int32))
                pos += L

    f_obj, f_tid, f_fr, f_vis, f_pwr, f_lid, f_av = [], [], [], [], [], [], []
    end_idx, y_l, seq_l, sid_l, ep_slices = [], [], [], [], []
    offset = 0
    for ep in eps:
        L = len(ep)
        sid = int(ep["scenario_id"].iloc[0])
        if use_v2_cache:
            ei = int(ep["episode_num"].iloc[0]) if "episode_num" in ep else int(ep["seq"].iloc[0] % 1000)
            a, b = eps_by_sid[(sid, ei)]
            ob = trk_cache[sid]["obj"][a:b]; ti = trk_cache[sid]["tids"][a:b]; lf = trk_cache[sid]["los"][a:b]
        else:
            ob, lf, ti = trk_by_ep[id(ep)]
        ls = np.clip((lf - los_mu) / los_sd, -8.0, 8.0).astype(np.float32)
        xv = ep[VISION_V2_NOBCS].to_numpy(np.float32)
        xp = ep[POWER_V2].to_numpy(np.float32)
        xl = ep[LIDAR_FEATS].to_numpy(np.float32)
        cam_ok = ep["cam_ok"].to_numpy(np.float32)
        pwr_ok = ep["pwr_valid"].to_numpy(np.float32)
        lid_ok = ep["lid_ok"].to_numpy(np.float32)
        av = np.column_stack([cam_ok, pwr_ok, lid_ok]).astype(np.float32)
        fr = np.concatenate([xv * cam_ok[:, None], ls * cam_ok[:, None]], axis=1).astype(np.float32)

        f_obj.append(ob); f_tid.append(ti); f_fr.append(fr)
        f_vis.append(xv * cam_ok[:, None]); f_pwr.append(xp * pwr_ok[:, None]); f_lid.append(xl * lid_ok[:, None]); f_av.append(av)
        ep_slices.append({"seq": int(ep["seq"].iloc[0]), "eid": str(ep["episode_id"].iloc[0]), "sid": sid, "offset": offset, "len": L, "t_sec": ep["t_sec"].to_numpy(np.float64), "blocked": (ep["blocked"].to_numpy() == 1)})
        y = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
        blk = ep["blocked"].to_numpy()
        w_end = np.arange(T - 1, L)
        valid = (blk[w_end] == 0) & (~np.isnan(y[w_end]).all(axis=1))
        if valid.any():
            vi = w_end[valid]
            end_idx.append((offset + vi).astype(np.int64))
            y_l.append(y[vi])
            seq_l.append(np.full(len(vi), int(ep["seq"].iloc[0]), dtype=np.int32))
            sid_l.append(np.full(len(vi), sid, dtype=np.int32))
        offset += L

    return {
        "T": T, "flat_obj": np.concatenate(f_obj), "flat_tid": np.concatenate(f_tid),
        "flat_fr": np.concatenate(f_fr), "flat_vis": np.concatenate(f_vis),
        "flat_pwr": np.concatenate(f_pwr), "flat_lid": np.concatenate(f_lid), "flat_av": np.concatenate(f_av),
        "end_idx": np.concatenate(end_idx), "y": np.concatenate(y_l), "seq": np.concatenate(seq_l), "sid": np.concatenate(sid_l),
        "ep_slices": ep_slices,
    }


def _eval_p4_checkpoints(ckpt_paths: list[Path], d: dict, is_fusion: bool, device: str) -> tuple[np.ndarray, list[float], float]:
    T = int(d["T"])
    f_obj, f_fr = d["flat_obj"].shape[2], d["flat_fr"].shape[1]
    mod_dims = {"vision": d["flat_vis"].shape[1], "power": d["flat_pwr"].shape[1], "lidar_2d": d["flat_lid"].shape[1]}
    offs = np.arange(-(T - 1), 1, dtype=np.int64)
    ps, thrs_l, tho_l = [], [], []
    for ckp in ckpt_paths:
        ck = torch.load(ckp, map_location=device, weights_only=False)
        mdl = (GeomAwareMultiObjectFusion(f_obj, f_fr, mod_dims, d=48) if is_fusion else GeomAwareTrajectoryTCN(f_obj, f_fr, d=48)).to(device)
        mdl.load_state_dict(ck["best_model"]); mdl.eval()
        zs = []
        ei_all = d["end_idx"]
        with torch.no_grad():
            for i in range(0, len(ei_all), 512):
                ei = ei_all[i : i + 512]
                wi = ei[:, None] + offs[None, :]
                w_obj = d["flat_obj"][wi].astype(np.float32)
                w_tid = d["flat_tid"][wi]; cur_tid = d["flat_tid"][ei]
                match = (w_tid[:, :, None, :] == cur_tid[:, None, :, None]) & (cur_tid[:, None, :, None] >= 0)
                xb_obj = torch.as_tensor(np.einsum("btks,btsf->btkf", match.astype(np.float32), w_obj), dtype=torch.float32, device=device)
                xb_fr = torch.as_tensor(d["flat_fr"][wi], dtype=torch.float32, device=device)
                if is_fusion:
                    xm = {
                        "vision": torch.as_tensor(d["flat_vis"][wi], dtype=torch.float32, device=device),
                        "power": torch.as_tensor(d["flat_pwr"][wi], dtype=torch.float32, device=device),
                        "lidar_2d": torch.as_tensor(d["flat_lid"][wi], dtype=torch.float32, device=device),
                    }
                    av = torch.as_tensor(d["flat_av"][wi], dtype=torch.float32, device=device)
                    zs.append(mdl(xb_obj, xb_fr, xm, av).float().cpu().numpy())
                else:
                    zs.append(mdl(xb_obj, xb_fr).float().cpu().numpy())
        cal = ck["calibration"]
        ps.append(_apply_platt(np.concatenate(zs, axis=0), cal["a"], cal["b"]))
        thrs_l.append(ck["val_thrs"]); tho_l.append(ck["thr_ho"])
        del mdl
    return np.mean(ps, axis=0), np.mean(thrs_l, axis=0).tolist(), float(np.mean(tho_l))


def _full_metrics_p4(d: dict, p: np.ndarray, thrs: list[float], thr_ho: float) -> dict:
    ho_ep, lt_ep = [], []
    for es in d["ep_slices"]:
        lo, hi = es["offset"], es["offset"] + es["len"]
        m = (d["end_idx"] >= lo) & (d["end_idx"] < hi)
        rk = np.zeros(es["len"], dtype=np.float64); em = np.zeros(es["len"], dtype=bool)
        loc = d["end_idx"][m] - lo
        rk[loc] = p[m].max(axis=1); rk[es["blocked"]] = 0.0; em[loc] = True
        ho_ep.append((es["t_sec"], rk, es["blocked"]))
        lt_ep.append((es["t_sec"], es["blocked"], rk, em))

    out = {"by_horizon": {}}
    for h_i, hc in enumerate(REAL_HORIZON_COLS):
        m = ~np.isnan(d["y"][:, h_i])
        out["by_horizon"][hc] = classification_summary(d["y"][m, h_i], p[m, h_i], threshold=thrs[h_i])
        if hc == "y_1":
            out["by_horizon"][hc]["pr_auc_ci95"] = block_bootstrap_ci(d["y"][m, h_i], p[m, h_i], episode_ids=d["seq"][m], n_blocks=20, n_boot=300, seed=42)
    out["lead_time_4bucket"] = recall_by_lead_time(lt_ep, threshold=thr_ho, buckets=((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)))
    out["lead_time_3bucket"] = recall_by_lead_time(lt_ep, threshold=thr_ho, buckets=((0.0, 0.5), (0.5, 1.0), (1.0, 2.0)))
    out["fa_targets"] = recall_at_fa_per_min(d["y"][:, 1], p[:, 1], ho_ep, targets_fa_per_min=(1.0, 2.0, 4.0, 6.0), cfg=HandoffConfig(risk_threshold=thr_ho), thr_grid=np.round(np.linspace(0.10, 0.96, 18), 3))
    out["handoff"] = event_level_handoff_summary(ho_ep, HandoffConfig(risk_threshold=thr_ho))
    out["per_scenario_y1"] = {}
    for s in sorted(np.unique(d["sid"]).tolist()):
        ms = (d["sid"] == s) & (~np.isnan(d["y"][:, 1]))
        if ms.any():
            out["per_scenario_y1"][f"s{int(s)}"] = classification_summary(d["y"][ms, 1], p[ms, 1], threshold=thrs[1])
    return out


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corridors = load_link_corridors(ROOT / "configs/link_annotations.yaml")
    p234 = json.loads((P234_DIR / "phase2_3_4_results.json").read_text(encoding="utf-8"))
    los_mu = np.asarray(p234["los_norm_stats"]["los_mu"], dtype=np.float32)
    los_sd = np.asarray(p234["los_norm_stats"]["los_sd"], dtype=np.float32)

    print("=== PART A: FROZEN PHASE 4 CHAMPION ENSEMBLE EVALUATION ON MM6 VAL [20,28] & TEST [21,24] ===", flush=True)
    va_p4 = _prepare_p4_eval_split([20, 28], None, los_mu, los_sd, corridors, T=27)
    te_p4 = _prepare_p4_eval_split([21, 24], None, los_mu, los_sd, corridors, T=27)
    ckpts_p4 = [P234_DIR / f"ms_7_geom_multi_obj_fusion_T27_s{s}.pt" for s in (0, 1, 2)]
    p_va_p4, thrs_p4, tho_p4 = _eval_p4_checkpoints(ckpts_p4, va_p4, True, device)
    p_te_p4, _, _ = _eval_p4_checkpoints(ckpts_p4, te_p4, True, device)
    val_res_p4 = _full_metrics_p4(va_p4, p_va_p4, thrs_p4, tho_p4)
    test_res_p4 = _full_metrics_p4(te_p4, p_te_p4, thrs_p4, tho_p4)
    print(f"  [p26_geom_fusion_p4_ens3] Val(y1={val_res_p4['by_horizon']['y_1']['pr_auc']:.4f}, ECE={val_res_p4['by_horizon']['y_1']['ece']:.4f}) | "
          f"Test(y05={test_res_p4['by_horizon']['y_0.5']['pr_auc']:.4f}, y1={test_res_p4['by_horizon']['y_1']['pr_auc']:.4f}, y2={test_res_p4['by_horizon']['y_2']['pr_auc']:.4f}, "
          f"FA<=2={test_res_p4['fa_targets']['fa_le_2_per_min']['frame_recall']:.3f}, OutRed={test_res_p4['handoff']['outage_reduction_pct']}%)", flush=True)

    # Save exact Test predictions & compute paired block-bootstrap vs P22 & P25
    buf_p = io.BytesIO(); np.savez_compressed(buf_p, y_true=te_p4["y"], probs=p_te_p4, sid=te_p4["sid"])
    atomic_write_bytes(buf_p.getvalue(), P234_DIR / "p26_p4_champion_test_preds.npz")

    split_te_eps = pd.read_pickle(SPLIT_V2 / "test_episodes.pkl")
    te_idx_t10_to_t27 = []
    off10 = 0
    for ep in split_te_eps:
        L = len(ep)
        blk = ep["blocked"].to_numpy(int); ye = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
        w10 = np.arange(9, L); vi10 = w10[(blk[w10] == 0) & (~np.isnan(ye[w10]).all(axis=1))]
        w27 = np.arange(26, L); vi27 = w27[(blk[w27] == 0) & (~np.isnan(ye[w27]).all(axis=1))]
        pmap = {int(v): off10 + idx for idx, v in enumerate(vi10)}
        te_idx_t10_to_t27.extend([pmap[int(v)] for v in vi27])
        off10 += len(vi10)
    idx_al = np.asarray(te_idx_t10_to_t27, dtype=np.int64)
    paired_p4 = {}
    for btag, pat in (
        ("p22_mm6_gated_tcn", "results/real_data/phase22/unified/mm6_all_gated_tcn_d48_s{s}_test_preds.npz"),
        ("p25_cam_ms_attn", "results/real_data/phase25/stage_c_camera/cam_p25_ms_attn_s{s}_test_preds.npz"),
    ):
        paths = [ROOT / pat.format(s=s) for s in (0, 1, 2)]
        zs = [np.load(p)["probs"][idx_al] for p in paths]
        yb = np.load(paths[0])["y_true"][idx_al]
        assert len(idx_al) == len(te_p4["y"]) and np.allclose(np.nan_to_num(yb[:, 1], -1), np.nan_to_num(te_p4["y"][:, 1], -1))
        pb_ens = np.mean(zs, axis=0)
        paired_p4[btag] = {}
        for h_i, hc in enumerate(REAL_HORIZON_COLS):
            mh = ~np.isnan(te_p4["y"][:, h_i])
            paired_p4[btag][f"{hc}_vs_s0"] = paired_block_bootstrap_diff(te_p4["y"][mh, h_i], p_te_p4[mh, h_i], zs[0][mh, h_i], episode_ids=te_p4["seq"][mh], n_boot=400, seed=42)
            paired_p4[btag][f"{hc}_vs_ens3"] = paired_block_bootstrap_diff(te_p4["y"][mh, h_i], p_te_p4[mh, h_i], pb_ens[mh, h_i], episode_ids=te_p4["seq"][mh], n_boot=400, seed=42)
    print("  [Paired Bootstrap p26_p4_champion_ens3 vs P22 s0 / ens3 y_1]:",
          paired_p4["p22_mm6_gated_tcn"]["y_1_vs_s0"], paired_p4["p22_mm6_gated_tcn"]["y_1_vs_ens3"], flush=True)

    # PART B: ONE-SHOT LOCKED HOLDOUT [18, 29]
    ho_out = {"evaluated": False}
    if all((OBJ_CACHE / f"dets_yolov8s_s{s}.npz").exists() for s in (18, 29)):
        print("\n=== PART B: ONE-SHOT LOCKED HOLDOUT EVALUATION ON UNBURNED [18, 29] ===", flush=True)
        ho_p4 = _prepare_p4_eval_split([18, 29], [18, 29], los_mu, los_sd, corridors, T=27)
        p_ho_p4, _, _ = _eval_p4_checkpoints(ckpts_p4, ho_p4, True, device)
        res_ho_p4 = _full_metrics_p4(ho_p4, p_ho_p4, thrs_p4, tho_p4)
        print(f"  [LOCKED HOLDOUT p4_champion_ens3] y05={res_ho_p4['by_horizon']['y_0.5']['pr_auc']:.4f}, y1={res_ho_p4['by_horizon']['y_1']['pr_auc']:.4f}, "
              f"y2={res_ho_p4['by_horizon']['y_2']['pr_auc']:.4f} | s18={res_ho_p4['per_scenario_y1']['s18']['pr_auc']:.4f}, s29={res_ho_p4['per_scenario_y1']['s29']['pr_auc']:.4f}", flush=True)
        append_ledger_row(LEDGER, exp_id="p26_p4_champion_locked_18_29", config={"ckpt": "ms_7_geom_multi_obj_fusion_T27"}, seed=999, split="locked_holdout_18_29",
                          metrics={"y1": res_ho_p4["by_horizon"]["y_1"]["pr_auc"], "s18": res_ho_p4["per_scenario_y1"]["s18"]["pr_auc"], "s29": res_ho_p4["per_scenario_y1"]["s29"]["pr_auc"]},
                          notes="One-shot locked holdout [18, 29] on frozen Phase 4 Val champion", repo_root=ROOT)
        ho_out = {"evaluated": True, "p4_champion_ens3": res_ho_p4}

    atomic_write_json({"val": val_res_p4, "test": test_res_p4, "paired_vs_baselines": paired_p4, "locked_holdout_18_29": ho_out}, P234_DIR / "p4_champion_final_eval.json")
    print(f"Saved {P234_DIR / 'p4_champion_final_eval.json'}", flush=True)


if __name__ == "__main__":
    main()
