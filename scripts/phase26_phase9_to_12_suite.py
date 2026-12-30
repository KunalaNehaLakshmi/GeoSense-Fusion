"""Phase 26 Phases 9, 10, 11 & 12 Suite: Early-Warning, Imbalance/Platt, 7-Subset Fusion & Locked Holdout [18, 29].

Enforces strict scientific discipline:
- All model selection, loss/tolerance selection, calibration, and threshold selection happen ONLY on Val [20, 28].
- Burned test [21, 24] is evaluated for historical Phase 22-25 comparison.
- Fresh locked holdout [18, 29] is ONLY evaluated once when `--eval-locked-holdout` is explicitly passed
  AFTER Phases 2-11 checkpoints, Platt scalers, and thresholds are frozen on disk.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_bytes, atomic_write_json
from geosense.data.los_geometry import (
    LOS_FRAME_COLS,
    OBJ_FEAT_COLS,
    build_track_aligned_windows,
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
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, REAL_HORIZON_COLS, VISION_FEATS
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
from geosense.models.phase25_models import BEVCorridorCNNPredictor
from geosense.models.trajectory_models import GeomAwareTrajectoryTCN

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/real_data"
OBJ_CACHE = ROOT / "results/real_data/phase26/object_cache"
P64_CACHE = ROOT / "results/real_data/phase24/power64_cache"
L2D_CACHE = ROOT / "data/features/real_data/lidar2d_cache"
OUT_DIR = ROOT / "results/real_data/phase26/phase9_to_12"
LEDGER = ROOT / "results/experiment_ledger.csv"

VISION_V2_NOBCS = [
    c for c in (
        VISION_FEATS + [
            "vis_flow_consistency", "trk_center_ax", "trk_center_ay",
            "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm",
        ]
    )
    if c not in ("vis_brightness", "vis_contrast", "vis_sharpness")
]
LEAD_BUCKETS_4 = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0))


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _platt_fit_apply(z_val: np.ndarray, y_val: np.ndarray, z_eval_list: list[np.ndarray]):
    a_l, b_l = [], []
    p_val = np.zeros_like(z_val, dtype=np.float32)
    p_evs = [np.zeros_like(z, dtype=np.float32) for z in z_eval_list]
    for h in range(3):
        m = ~np.isnan(y_val[:, h])
        yh = y_val[m, h].astype(int)
        zh = z_val[m, h].reshape(-1, 1)
        if len(np.unique(yh)) >= 2:
            lr = LogisticRegression(C=1.0, max_iter=300).fit(zh, yh)
            a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        else:
            a, b = 1.0, 0.0
        a_l.append(a); b_l.append(b)
        p_val[:, h] = 1.0 / (1.0 + np.exp(-np.clip(z_val[:, h] * a + b, -40.0, 40.0)))
        for ei, z_ev in enumerate(z_eval_list):
            p_evs[ei][:, h] = 1.0 / (1.0 + np.exp(-np.clip(z_ev[:, h] * a + b, -40.0, 40.0)))
    return p_val, p_evs, a_l, b_l


def _apply_platt(z: np.ndarray, a_l: list[float], b_l: list[float]) -> np.ndarray:
    out = np.zeros_like(z, dtype=np.float32)
    for h in range(3):
        out[:, h] = 1.0 / (1.0 + np.exp(-np.clip(z[:, h] * a_l[h] + b_l[h], -40.0, 40.0)))
    return out


def _build_mm_traj_bundle(sids: list[int], corridors: dict, stats: dict | None = None, T: int = 27) -> dict:
    """Build causal per-object trajectory + frame-LOS + Power64 + 2D-LiDAR + GPS arrays per scenario list."""
    # Preload Power64 and LiDAR caches
    p64_maps = {}
    l2d_maps = {}
    for sid in sids:
        zp = np.load(P64_CACHE / f"s{sid}_pwr64.npz")
        p64_maps[sid] = ({int(s): i for i, s in enumerate(zp["sample_index"].astype(np.int64))}, zp["pwr64"])
        lp = L2D_CACHE / f"s{sid:02d}_lidar2d.npz"
        if lp.exists():
            l2d_maps[sid] = load_lidar2d_cache_map(sid, L2D_CACHE, PROC)

    raw_los, raw_vis, raw_pwr, raw_lid, raw_gps, bundles = [], [], [], [], [], []
    for sid in sids:
        det_z = np.load(OBJ_CACHE / f"dets_yolov8s_s{sid}.npz")
        dets = det_z["dets"].astype(np.float32)
        eps = pd.read_pickle(PROC / f"scenario{sid}_episodes.pkl")
        pos, tid_off = 0, 0
        idx_map_p, mat_p = p64_maps[sid]
        l_map = l2d_maps.get(sid)
        for ep in eps:
            L = len(ep)
            if (ep["cam_ok"].to_numpy(np.float32) < 0.5).all():
                ep = enrich_yolo_trk_from_dets(ep, dets[pos : pos + L])
            dt = compute_episode_dt_s(ep["t_sec"].to_numpy(np.float64))
            obj_arr, los_arr, tid_arr, _ = extract_episode_los_tracks(
                dets[pos : pos + L], ep["t_sec"].to_numpy(np.float64), corridors[sid], tracker_kind="deepsort", conf_thr=0.20
            )
            los_df = pd.DataFrame(los_arr, columns=LOS_FRAME_COLS)
            pos += L
            tid_arr = np.where(tid_arr >= 0, tid_arr + tid_off, -1)
            tid_off += 10000

            prows = [idx_map_p[int(s)] for s in ep["sample_index"].to_numpy(np.int64)]
            pv = ep["pwr_valid"].to_numpy(np.float32)
            p_df, _ = compute_causal_power64_p26(mat_p[prows], dt, pv)

            lok = ep["lid_ok"].to_numpy(np.float32).copy()
            if l_map is not None and (lok > 0.5).any():
                row_map, bev_all, _ = l_map
                lrows = [row_map.get((str(eid), int(sidx)), -1) for eid, sidx in zip(ep["episode_id"], ep["sample_index"])]
                bev_hit = np.array([r >= 0 for r in lrows], dtype=bool)
                bev = np.zeros((L, 2, 32, 32), dtype=np.float32)
                for ri, bi in enumerate(lrows):
                    if bi >= 0:
                        bev[ri] = bev_all[bi]
                lok = np.where(bev_hit, lok, 0.0).astype(np.float32)
                lt_extra = compute_causal_lidar_temporal_features(bev, ep["lid_min_range"].to_numpy(np.float32), dt, lok)
                lt_df = pd.concat([ep[list(LIDAR_FEATS)].reset_index(drop=True), lt_extra.reset_index(drop=True)], axis=1)
            else:
                bev = np.zeros((L, 2, 32, 32), dtype=np.float32)
                lt_df = pd.DataFrame({c: np.zeros(L, dtype=np.float32) for c in list(LIDAR_FEATS) + list(LIDAR_TEMP_EXTRA_COLS)})

            raw_los.append(los_df)
            raw_vis.append(ep[[c for c in VISION_V2_NOBCS if c in ep.columns]])
            raw_pwr.append(p_df[pv > 0.5])
            if (lok > 0.5).any():
                raw_lid.append(lt_df[lok > 0.5])
            gok = ep["gps_ok"].to_numpy(np.float32)
            if (gok > 0.5).any():
                raw_gps.append(ep.loc[gok > 0.5, list(GPS_FEATS)])
            bundles.append((ep, obj_arr, tid_arr, los_df, p_df, lt_df, bev.astype(np.float16), lok))

    los_cols = list(LOS_FRAME_COLS)
    vis_cols = [c for c in VISION_V2_NOBCS if c in bundles[0][0].columns]
    pwr_cols = list(POWER64_P26_COLS)
    lid_cols = list(LIDAR_FEATS) + list(LIDAR_TEMP_EXTRA_COLS)
    gps_cols = list(GPS_FEATS)

    if stats is None:
        def _fit_d(dfs, cols):
            if not dfs:
                return {c: (0.0, 1.0) for c in cols}
            dc = pd.concat(dfs, ignore_index=True)
            out = {}
            for c in cols:
                v = pd.to_numeric(dc[c], errors="coerce").to_numpy(np.float64)
                v = v[np.isfinite(v)]
                out[c] = (float(v.mean()) if len(v) else 0.0, max(float(v.std()), 1e-6) if len(v) else 1.0)
            return out
        stats = {
            "los": _fit_d(raw_los, los_cols),
            "vis": _fit_d(raw_vis, vis_cols),
            "pwr": _fit_d(raw_pwr, pwr_cols),
            "lid": _fit_d(raw_lid, lid_cols),
            "gps": _fit_d(raw_gps, gps_cols),
        }

    flat_obj, flat_tid, flat_frm, flat_pwr, flat_lid, flat_bev, flat_gps = [], [], [], [], [], [], []
    flat_pav, flat_lav, flat_cav = [], [], []
    e_idx_l, y_l, y_smooth_l, ep_meta, sids_w = [], [], [], [], []
    offset = 0

    for ep, obj_arr, tid_arr, los_df, p_df, lt_df, bev_m, lok in bundles:
        L = len(ep)
        pv = ep["pwr_valid"].to_numpy(np.float32)
        gok = ep["gps_ok"].to_numpy(np.float32)
        cok = ep["cam_ok"].to_numpy(np.float32)

        def _norm(df_in, cols, st, mask):
            return np.column_stack([
                np.clip(np.nan_to_num(((pd.to_numeric(df_in[c], errors="coerce").to_numpy(np.float32) - st[c][0]) / st[c][1]) * mask, 0.0), -8.0, 8.0)
                for c in cols
            ]).astype(np.float32)

        x_los = _norm(los_df, los_cols, stats["los"], cok)
        x_vis = _norm(ep, vis_cols, stats["vis"], cok)
        x_frm = np.concatenate([x_los, x_vis], axis=1)
        x_pwr = _norm(p_df, pwr_cols, stats["pwr"], pv)
        x_lid = _norm(lt_df, lid_cols, stats["lid"], lok)
        x_gps = _norm(ep, gps_cols, stats["gps"], gok)

        flat_obj.append(obj_arr.astype(np.float16))
        flat_tid.append(tid_arr.astype(np.int32))
        flat_frm.append(x_frm)
        flat_pwr.append(x_pwr)
        flat_lid.append(x_lid)
        flat_bev.append(bev_m)
        flat_gps.append(x_gps)
        flat_pav.append(pv)
        flat_lav.append(lok)
        flat_cav.append(cok)

        if L >= T:
            blk = ep["blocked"].to_numpy(int)
            y_ep = ep[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
            # Causal training-only +/-1 frame target smoothing (NEVER used for Val or Test evaluation)
            y_sm = y_ep.copy()
            for h in range(3):
                yh = y_ep[:, h]
                pos_arr = np.nan_to_num(yh, nan=0.0)
                pad = np.pad(pos_arr, (1, 1), mode="edge")
                sm = np.maximum(pos_arr, 0.5 * np.maximum(pad[:-2], pad[2:]))
                y_sm[:, h] = np.where(np.isnan(yh), np.nan, sm)

            w_end = np.arange(T - 1, L)
            valid = (blk[w_end] == 0) & (~np.isnan(y_ep[w_end]).all(axis=1))
            if valid.any():
                vi = w_end[valid]
                ep_meta.append((ep, vi))
                e_idx_l.append((offset + vi).astype(np.int64))
                y_l.append(y_ep[vi])
                y_smooth_l.append(y_sm[vi])
                sids_w.append(np.full(len(vi), int(ep["scenario_id"].iloc[0]), dtype=np.int32))
            else:
                ep_meta.append((ep, np.empty(0, dtype=np.int64)))
        else:
            ep_meta.append((ep, np.empty(0, dtype=np.int64)))
        offset += L

    return {
        "T": T,
        "flat_obj": np.concatenate(flat_obj, axis=0),
        "flat_tid": np.concatenate(flat_tid, axis=0),
        "flat_frm": np.concatenate(flat_frm, axis=0),
        "flat_pwr": np.concatenate(flat_pwr, axis=0),
        "flat_lid": np.concatenate(flat_lid, axis=0),
        "flat_bev": np.concatenate(flat_bev, axis=0),
        "flat_gps": np.concatenate(flat_gps, axis=0),
        "flat_pav": np.concatenate(flat_pav, axis=0),
        "flat_lav": np.concatenate(flat_lav, axis=0),
        "flat_cav": np.concatenate(flat_cav, axis=0),
        "end_idx": np.concatenate(e_idx_l, axis=0),
        "y": np.concatenate(y_l, axis=0),
        "y_smooth": np.concatenate(y_smooth_l, axis=0),
        "sid": np.concatenate(sids_w, axis=0),
        "ep_meta": ep_meta,
        "stats": stats,
        "dims": {
            "obj": len(OBJ_FEAT_COLS),
            "frm": len(los_cols) + len(vis_cols),
            "pwr": len(pwr_cols),
            "lid": len(lid_cols),
            "gps": len(gps_cols),
        },
    }


def _ensure_gpu_cache(d: dict, device: str) -> dict:
    """Keep flat tabular/track tensors resident on GPU (~140 MB/split); keep BEV on CPU for zero-VRAM pressure."""
    if "_gpu" in d:
        return d["_gpu"]
    g = {
        "flat_obj": torch.from_numpy(d["flat_obj"]).to(device),
        "flat_tid": torch.from_numpy(d["flat_tid"]).to(device),
        "flat_frm": torch.from_numpy(d["flat_frm"]).to(device),
        "flat_pwr": torch.from_numpy(d["flat_pwr"]).to(device),
        "flat_lid": torch.from_numpy(d["flat_lid"]).to(device),
        "flat_gps": torch.from_numpy(d["flat_gps"]).to(device),
        "flat_pav": torch.from_numpy(d["flat_pav"]).to(device),
        "flat_lav": torch.from_numpy(d["flat_lav"]).to(device),
        "flat_cav": torch.from_numpy(d["flat_cav"]).to(device),
        "end_idx": d["end_idx"],
        "rel_np": np.arange(-(int(d["T"]) - 1), 1, dtype=np.int64)[None, :],
        "rel_t": torch.arange(-(int(d["T"]) - 1), 1, dtype=torch.long, device=device)[None, :],
    }
    d["_gpu"] = g
    return g


def _gather_batch(d: dict, b_idxs: np.ndarray, device: str, need_bev: bool = True):
    """GPU-native causal track-aligned `(B, T, K, F)` & sensor gather; uploads BEV only when `need_bev` is True."""
    g = _ensure_gpu_cache(d, device)
    ei_np = g["end_idx"][b_idxs]
    ei_t = torch.as_tensor(ei_np, dtype=torch.long, device=device)
    wi_t = ei_t[:, None] + g["rel_t"]
    w_obj = g["flat_obj"][wi_t].float()
    w_tid = g["flat_tid"][wi_t]
    cur_tid = g["flat_tid"][ei_t]
    match = (w_tid[:, :, None, :] == cur_tid[:, None, :, None]) & (cur_tid[:, None, :, None] >= 0)
    xo = torch.einsum("btks,btsf->btkf", match.float(), w_obj)

    xf = g["flat_frm"][wi_t]
    ca = g["flat_cav"][wi_t]
    xp = g["flat_pwr"][wi_t]
    pa = g["flat_pav"][wi_t]
    xl = g["flat_lid"][wi_t]
    la = g["flat_lav"][wi_t]
    xg = g["flat_gps"][wi_t]
    ga = torch.ones_like(pa)
    if need_bev and (la[:, -1] > 0.5).any():
        wi_np = ei_np[:, None] + g["rel_np"]
        xb = torch.as_tensor(d["flat_bev"][wi_np], dtype=torch.float32, device=device)
    else:
        xb = torch.zeros((len(ei_np), int(d["T"]), 2, 32, 32), dtype=torch.float32, device=device)
    return xo, xf, ca, xp, pa, xb, xl, la, xg, ga


class UnifiedGeomTrajFusion(torch.nn.Module):
    """Unified geometry-aware multimodal model supporting arbitrary sensor subsets via explicit zero masking."""

    def __init__(self, obj_dim: int, frm_dim: int, pwr_dim: int, lid_dim: int, gps_dim: int, d: int = 64, n_out: int = 3, dropout: float = 0.2):
        super().__init__()
        self.d = d
        self.traj_branch = GeomAwareTrajectoryTCN(f_obj=obj_dim, f_frame=frm_dim, d=d, n_horizons=n_out, dropout=dropout)
        # Auxiliary branches
        self.pwr_enc = torch.nn.Sequential(torch.nn.Linear(pwr_dim, d // 2), torch.nn.LayerNorm(d // 2), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.lid_bev = BEVCorridorCNNPredictor(out=d // 2, n_out=n_out, head_kind="gru", res_blocks=True, dropout=dropout)
        self.lid_tab = torch.nn.Sequential(torch.nn.Linear(lid_dim, d // 2), torch.nn.LayerNorm(d // 2), torch.nn.GELU(), torch.nn.Dropout(dropout))
        self.gps_enc = torch.nn.Sequential(torch.nn.Linear(gps_dim, 16), torch.nn.LayerNorm(16), torch.nn.GELU())
        self.aux_temporal = torch.nn.GRU(d // 2 + d // 2 + 16, d, batch_first=True)
        # Separate horizon-tuned refinement heads
        self.head_base = torch.nn.Linear(d * 2, d)
        self.horiz_heads = torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(d, 1)) for _ in range(n_out)
        ])

    def forward(
        self,
        x_obj: torch.Tensor, x_frm: torch.Tensor, cam_av: torch.Tensor,
        x_pwr: torch.Tensor, pwr_av: torch.Tensor,
        x_bev: torch.Tensor, x_lid: torch.Tensor, lid_av: torch.Tensor,
        x_gps: torch.Tensor, gps_av: torch.Tensor,
        use_cam: bool = True, use_pwr: bool = True, use_lid: bool = True, use_gps: bool = True,
    ) -> torch.Tensor:
        B, T, K, _ = x_obj.shape
        device = x_obj.device
        if use_cam:
            _, h_cam = self.traj_branch.encode_features(x_obj, x_frm)
            h_cam = h_cam * (cam_av[:, -1:] > 0.5).float()
        else:
            h_cam = torch.zeros(B, self.d, device=device)

        hp = self.pwr_enc(x_pwr) * pwr_av.unsqueeze(-1) if use_pwr else torch.zeros(B, T, self.d // 2, device=device)
        if use_lid and (lid_av[:, -1] > 0.5).any():
            nz = (lid_av[:, -1] > 0.5).nonzero(as_tuple=True)[0]
            tl = min(T, 10)
            xb_n = x_bev[nz, -tl:]
            delta = torch.zeros_like(xb_n[:, :, 1:2])
            if tl > 1:
                delta[:, 1:] = torch.abs(xb_n[:, 1:, 1:2] - xb_n[:, :-1, 1:2])
            corr = self.lid_bev.corridor_map.expand(len(nz), tl, 1, 32, 32)
            hb_sub = self.lid_bev.net(torch.cat([xb_n, delta, corr], dim=2).reshape(len(nz) * tl, 4, 32, 32)).reshape(len(nz), tl, -1)
            hb = torch.zeros(B, T, self.d // 2, device=device, dtype=hb_sub.dtype)
            hb[nz, -tl:] = hb_sub
            hl = (hb + self.lid_tab(x_lid).to(hb.dtype)) * lid_av.unsqueeze(-1).to(hb.dtype)
        else:
            hl = torch.zeros(B, T, self.d // 2, device=device, dtype=hp.dtype)
        hg = self.gps_enc(x_gps) * gps_av.unsqueeze(-1) if use_gps else torch.zeros(B, T, 16, device=device, dtype=hp.dtype)

        h_aux_seq, _ = self.aux_temporal(torch.cat([hp.to(hl.dtype), hl, hg.to(hl.dtype)], dim=-1))
        h_aux = h_aux_seq[:, -1] if (use_pwr or use_lid or use_gps) else torch.zeros(B, self.d, device=device)
        joint = F.gelu(self.head_base(torch.cat([h_cam, h_aux], dim=-1)))
        return torch.cat([head(joint) for head in self.horiz_heads], dim=-1)


def _asymmetric_bce_loss(logits: torch.Tensor, y: torch.Tensor, pos_weight: torch.Tensor, gamma_neg: float = 3.0, gamma_pos: float = 0.0) -> torch.Tensor:
    mask = ~torch.isnan(y)
    if not mask.any():
        return logits.sum() * 0.0
    yt = torch.nan_to_num(y, nan=0.0).clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(logits, yt, reduction="none")
    probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    pt = torch.where(yt > 0.5, probs, 1.0 - probs)
    gam = torch.where(yt > 0.5, torch.full_like(bce, gamma_pos), torch.full_like(bce, gamma_neg))
    w = torch.where(yt > 0.5, pos_weight.view(1, -1), torch.ones_like(bce)) * ((1.0 - pt) ** gam)
    return (bce * w * mask.to(bce.dtype)).sum() / mask.sum().clamp(min=1)


def _causal_confirm_risk(r: np.ndarray, thr: float, k: int) -> np.ndarray:
    if k <= 1:
        return r
    hit = (r >= thr).astype(int)
    consec = np.zeros_like(hit)
    for idx in range(len(hit)):
        consec[idx] = consec[idx - 1] + 1 if (hit[idx] and idx > 0) else hit[idx]
    return np.where(consec >= k, r, 0.0).astype(r.dtype)


def _eval_bundle(y: np.ndarray, p: np.ndarray, sid: np.ndarray, ep_meta: list, thrs: list[float], do_boot: bool = True) -> dict:
    ep_ids = np.empty(len(y), dtype=object); ep_ids[:] = ""
    pos = 0
    ep_tuples_lt = []
    ep_tuples_ho = []
    for ep_df, widx in ep_meta:
        k = len(widx)
        probs_ep = np.zeros(len(ep_df), dtype=np.float32)
        mask_ep = np.zeros(len(ep_df), dtype=bool)
        blk_ep = (ep_df["blocked"].to_numpy(int) == 1)
        if k > 0:
            ep_ids[pos : pos + k] = str(ep_df["episode_id"].iloc[0])
            probs_ep[widx] = p[pos : pos + k, 1]
            probs_ep[blk_ep] = 0.0
            mask_ep[widx] = True
            pos += k
        t_ep = ep_df["t_sec"].to_numpy(np.float64)
        ep_tuples_lt.append((t_ep, blk_ep, probs_ep, mask_ep))
        ep_tuples_ho.append((t_ep, probs_ep, blk_ep))

    out = {"by_horizon": {}}
    for h_i, hc in enumerate(REAL_HORIZON_COLS):
        m = ~np.isnan(y[:, h_i])
        out["by_horizon"][hc] = classification_summary(y[m, h_i], p[m, h_i], threshold=thrs[h_i])
        if do_boot and hc == "y_1":
            out["by_horizon"][hc]["pr_auc_ci95"] = block_bootstrap_ci(y[m, h_i], p[m, h_i], episode_ids=ep_ids[m], n_boot=300, seed=42)
    cfg = HandoffConfig(risk_threshold=float(thrs[1]))
    out["lead_time_4bucket"] = recall_by_lead_time(ep_tuples_lt, threshold=float(thrs[1]), buckets=LEAD_BUCKETS_4)
    out["fa_targets"] = recall_at_fa_per_min(y[:, 1], p[:, 1], ep_tuples_ho, targets_fa_per_min=(1.0, 2.0, 4.0, 6.0), cfg=cfg, thr_grid=np.round(np.linspace(0.10, 0.96, 18), 3))
    out["handoff"] = event_level_handoff_summary(ep_tuples_ho, cfg=cfg)
    # Per-scenario y_1 summary
    out["per_scenario_y1"] = {}
    for s in sorted(np.unique(sid).tolist()):
        ms = (sid == s) & (~np.isnan(y[:, 1]))
        if ms.any():
            out["per_scenario_y1"][f"s{int(s)}"] = classification_summary(y[ms, 1], p[ms, 1], threshold=thrs[1])
    return out


def _train_eval_unified(
    tag: str, tr: dict, va: dict, te: dict, seed: int, device: str,
    use_cam: bool = True, use_pwr: bool = True, use_lid: bool = True, use_gps: bool = True,
    loss_kind: str = "wbce_cap8", train_smooth: bool = False, epochs: int = 14, batch_size: int = 256,
) -> dict:
    _set_seed(seed); rng = np.random.default_rng(seed)
    dims = tr["dims"]
    mdl = UnifiedGeomTrajFusion(dims["obj"], dims["frm"], dims["pwr"], dims["lid"], dims["gps"], d=64, n_out=3, dropout=0.20).to(device)
    y_train_tgt = tr["y_smooth"] if train_smooth else tr["y"]
    if loss_kind == "bce_unweighted":
        pw = torch.ones(3, dtype=torch.float32, device=device)
    elif loss_kind == "wbce_cap4":
        pw = torch.tensor([min(float((np.nansum(y_train_tgt[:, h] == 0) + 1.0) / max(float(np.nansum(y_train_tgt[:, h] == 1)), 1.0)), 4.0) for h in range(3)], dtype=torch.float32, device=device)
    else:
        pw = torch.tensor([min(float((np.nansum(y_train_tgt[:, h] == 0) + 1.0) / max(float(np.nansum(y_train_tgt[:, h] == 1)), 1.0)), 8.0) for h in range(3)], dtype=torch.float32, device=device)

    n_tr = len(tr["y"])

    def _pred_logits(d: dict, stride: int = 1) -> np.ndarray:
        mdl.eval(); zs = []
        idxs = np.arange(0, len(d["y"]), stride)
        with torch.no_grad():
            for i in range(0, len(idxs), 512):
                xo, xf, ca, xp, pa, xb, xl, la, xg, ga = _gather_batch(d, idxs[i : i + 512], device, need_bev=use_lid)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    zs.append(mdl(xo, xf, ca, xp, pa, xb, xl, la, xg, ga, use_cam, use_pwr, use_lid, use_gps).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    ck_p = OUT_DIR / f"{tag}_s{seed}.pt"
    t0 = time.perf_counter()
    if ck_p.exists():
        ck = torch.load(ck_p, map_location=device, weights_only=False)
        mdl.load_state_dict(ck["best_model"]); mdl.eval()
        zv = _pred_logits(va, stride=1); zte = _pred_logits(te, stride=1)
        al, bl = ck["cal"]["a"], ck["cal"]["b"]
        pv_raw = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
        pv_cal = _apply_platt(zv, al, bl)
        pte_cal = _apply_platt(zte, al, bl)
        thrs = ck["thrs"]
        ece_pre = classification_summary(va["y"][~np.isnan(va["y"][:, 1]), 1], pv_raw[~np.isnan(va["y"][:, 1]), 1], threshold=thrs[1])["ece"]
        val_m = _eval_bundle(va["y"], pv_cal, va["sid"], va["ep_meta"], thrs, True)
        test_m = _eval_bundle(te["y"], pte_cal, te["sid"], te["ep_meta"], thrs, True)
    else:
        opt = torch.optim.AdamW(mdl.parameters(), lr=1.2e-3, weight_decay=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        bv, bst = -1.0, None
        va_sub_y = va["y"][::4]
        for _ in range(epochs):
            mdl.train()
            order = rng.permutation(n_tr)
            for i in range(0, n_tr, batch_size):
                b = order[i : i + batch_size]
                xo, xf, ca, xp, pa, xb, xl, la, xg, ga = _gather_batch(tr, b, device, need_bev=use_lid)
                yb = torch.from_numpy(y_train_tgt[b]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                    logits = mdl(xo, xf, ca, xp, pa, xb, xl, la, xg, ga, use_cam, use_pwr, use_lid, use_gps)
                    if loss_kind == "focal_g1.5":
                        loss = masked_bce_with_options(logits, yb, pw, focal_gamma=1.5)
                    elif loss_kind == "asymmetric":
                        loss = _asymmetric_bce_loss(logits, yb, pw, gamma_neg=3.0, gamma_pos=0.0)
                    else:
                        loss = masked_bce_with_options(logits, yb, pw)
                loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0); opt.step()
            sch.step()
            zv = _pred_logits(va, stride=4); m1 = ~np.isnan(va_sub_y[:, 1])
            vp = classification_summary(va_sub_y[m1, 1], 1.0 / (1.0 + np.exp(-np.clip(zv[m1, 1], -40, 40))))["pr_auc"]
            if vp > bv:
                bv = vp; bst = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}

        mdl.load_state_dict(bst); mdl.eval()
        zv = _pred_logits(va, stride=1); zte = _pred_logits(te, stride=1)
        pv_raw = 1.0 / (1.0 + np.exp(-np.clip(zv, -40.0, 40.0)))
        pv_cal, [pte_cal], al, bl = _platt_fit_apply(zv, va["y"], [zte])
        thrs = [tune_threshold_val(va["y"][~np.isnan(va["y"][:, h]), h], pv_cal[~np.isnan(va["y"][:, h]), h]) for h in range(3)]
        ece_pre = classification_summary(va["y"][~np.isnan(va["y"][:, 1]), 1], pv_raw[~np.isnan(va["y"][:, 1]), 1], threshold=thrs[1])["ece"]
        val_m = _eval_bundle(va["y"], pv_cal, va["sid"], va["ep_meta"], thrs, True)
        test_m = _eval_bundle(te["y"], pte_cal, te["sid"], te["ep_meta"], thrs, True)

        buf = io.BytesIO()
        torch.save({
            "best_model": bst, "cal": {"a": al, "b": bl}, "thrs": thrs, "stats": tr["stats"], "dims": dims,
            "flags": {"use_cam": use_cam, "use_pwr": use_pwr, "use_lid": use_lid, "use_gps": use_gps},
        }, buf)
        atomic_write_bytes(buf.getvalue(), ck_p)
    del mdl; gc.collect()
    if device == "cuda": torch.cuda.empty_cache()

    return {
        "tag": tag, "seed": seed, "loss_kind": loss_kind, "train_smooth": train_smooth,
        "val_ece_pre_platt": round(float(ece_pre), 4),
        "val": val_m, "test": test_m, "thrs": thrs,
        "ckpt": str(ck_p.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ck_p),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "_p_val": pv_cal, "_p_te": pte_cal, "_z_val": zv, "_z_te": zte,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-locked-holdout", action="store_true", help="ONLY pass after Phase 2-11 models are frozen on Val!")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corridors = load_link_corridors(ROOT / "configs/link_annotations.yaml")

    print("=== LOADING MM6 MULTIMODAL TRAJECTORY BUNDLES (T=27 ~ 3s) ===", flush=True)
    tr = _build_mm_traj_bundle([17, 25], corridors, T=27)
    va = _build_mm_traj_bundle([20, 28], corridors, stats=tr["stats"], T=27)
    te = _build_mm_traj_bundle([21, 24], corridors, stats=tr["stats"], T=27)

    # PHASE 10: Loss / Imbalance & Training-Only +/-1 Tolerance Comparison on Val [20, 28]
    print("\n=== PHASE 10: LOSS, TOLERANCE & PLATT CALIBRATION ABLATIONS ===", flush=True)
    p10_runs = []
    for ltag, lkind, sm in (
        ("p10_bce_unweighted", "bce_unweighted", False),
        ("p10_wbce_cap4", "wbce_cap4", False),
        ("p10_wbce_cap8", "wbce_cap8", False),
        ("p10_focal_g1.5", "focal_g1.5", False),
        ("p10_asymmetric", "asymmetric", False),
        ("p10_wbce_cap8_tol1", "wbce_cap8", True),
    ):
        r = _train_eval_unified(ltag, tr, va, te, seed=0, device=device, use_lid=False, loss_kind=lkind, train_smooth=sm, epochs=15)
        p10_runs.append(r)
        print(f"  [{ltag:22s}] Val y1={r['val']['by_horizon']['y_1']['pr_auc']:.4f} (ECE pre={r['val_ece_pre_platt']:.4f}->post={r['val']['by_horizon']['y_1']['ece']:.4f}) | "
              f"Test y1={r['test']['by_horizon']['y_1']['pr_auc']:.4f}, y2={r['test']['by_horizon']['y_2']['pr_auc']:.4f}", flush=True)
    best_p10 = max(p10_runs, key=lambda r: (r["val"]["by_horizon"]["y_1"]["pr_auc"], -r["val"]["by_horizon"]["y_1"]["ece"]))

    # PHASE 11: 7-Subset Multimodal Ablation Matrix using Val-selected loss/tolerance
    print(f"\n=== PHASE 11: 7-SUBSET MATRIX (Val winner loss={best_p10['loss_kind']}, tol={best_p10['train_smooth']}) ===", flush=True)
    subsets = [
        ("p11_1_power_only", False, True, False, False),
        ("p11_2_cam_traj_only", True, False, False, False),
        ("p11_3_cam_plus_power", True, True, False, False),
        ("p11_4_cam_plus_lidar", True, False, True, False),
        ("p11_5_power_plus_lidar", False, True, True, False),
        ("p11_6_cam_pwr_lidar", True, True, True, False),
        ("p11_7_full_geom_fusion", True, True, True, True),
    ]
    subset_runs = []
    for sname, uc, up, ul, ug in subsets:
        r = _train_eval_unified(
            sname, tr, va, te, seed=0, device=device,
            use_cam=uc, use_pwr=up, use_lid=ul, use_gps=ug,
            loss_kind=best_p10["loss_kind"], train_smooth=best_p10["train_smooth"], epochs=16,
        )
        subset_runs.append(r)
        print(f"  [{sname:24s}] Val(y05={r['val']['by_horizon']['y_0.5']['pr_auc']:.4f}, y1={r['val']['by_horizon']['y_1']['pr_auc']:.4f}, y2={r['val']['by_horizon']['y_2']['pr_auc']:.4f}) | "
              f"Test(y05={r['test']['by_horizon']['y_0.5']['pr_auc']:.4f}, y1={r['test']['by_horizon']['y_1']['pr_auc']:.4f}, y2={r['test']['by_horizon']['y_2']['pr_auc']:.4f})", flush=True)

    # Confirm Top Val Camera-Traj vs Top Val Full Fusion across seeds 0, 1, 2
    full_winner_name = max([r for r in subset_runs if r["tag"] in ("p11_6_cam_pwr_lidar", "p11_7_full_geom_fusion")],
                           key=lambda r: r["val"]["by_horizon"]["y_1"]["pr_auc"])["tag"]
    sub_map = {s[0]: s[1:] for s in subsets}
    multiseed = {}
    for wname in ("p11_2_cam_traj_only", full_winner_name):
        uc, up, ul, ug = sub_map[wname]
        runs = [next(r for r in subset_runs if r["tag"] == wname)]
        for sd in (1, 2):
            rs = _train_eval_unified(wname, tr, va, te, seed=sd, device=device, use_cam=uc, use_pwr=up, use_lid=ul, use_gps=ug, loss_kind=best_p10["loss_kind"], train_smooth=best_p10["train_smooth"], epochs=16)
            runs.append(rs)
        p_val_ens = np.mean([r["_p_val"] for r in runs], axis=0)
        p_te_ens = np.mean([r["_p_te"] for r in runs], axis=0)
        ens_thrs = [tune_threshold_val(va["y"][~np.isnan(va["y"][:, h]), h], p_val_ens[~np.isnan(va["y"][:, h]), h]) for h in range(3)]
        multiseed[wname] = {
            "runs": [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs],
            "val_ensemble": _eval_bundle(va["y"], p_val_ens, va["sid"], va["ep_meta"], ens_thrs, True),
            "test_ensemble": _eval_bundle(te["y"], p_te_ens, te["sid"], te["ep_meta"], ens_thrs, True),
            "y1_val_mean": round(float(np.mean([r["val"]["by_horizon"]["y_1"]["pr_auc"] for r in runs])), 4),
            "y1_test_mean": round(float(np.mean([r["test"]["by_horizon"]["y_1"]["pr_auc"] for r in runs])), 4),
            "y1_test_std": round(float(np.std([r["test"]["by_horizon"]["y_1"]["pr_auc"] for r in runs])), 4),
        }
        append_ledger_row(LEDGER, exp_id=f"p26_{wname}_ens3", config={"flags": sub_map[wname]}, seed=999, split="val+test",
                          metrics={"val_y1": multiseed[wname]["val_ensemble"]["by_horizon"]["y_1"]["pr_auc"], "test_y1": multiseed[wname]["test_ensemble"]["by_horizon"]["y_1"]["pr_auc"]},
                          notes="Phase 11 3-seed ensemble mean", repo_root=ROOT)

    # PHASE 12: Day/Night & Gaussian Jitter / Modality-Dropout + Feature-Group Ablations (Frozen Finalist)
    print("\n=== PHASE 12: ROBUSTNESS, DAY/NIGHT, FEATURE-GROUP ABLATIONS & PERTURBATIONS ===", flush=True)
    uc, up, ul, ug = sub_map[full_winner_name]
    robustness = {}
    def _eval_ckpt_perturbed(
        d: dict, ckpt_paths: list[Path], gauss_std: float = 0.0, drop_mod: str | None = None,
        zero_obj_cols: tuple[int, ...] = (), zero_frm_cols: tuple[int, ...] = (),
    ):
        ps = []
        thrs_0 = None
        for ckp in ckpt_paths:
            ck = torch.load(ckp, map_location=device, weights_only=False)
            thrs_0 = ck["thrs"]
            dims = ck["dims"]
            fl = ck["flags"]
            mdl = UnifiedGeomTrajFusion(dims["obj"], dims["frm"], dims["pwr"], dims["lid"], dims["gps"], d=64).to(device)
            mdl.load_state_dict(ck["best_model"]); mdl.eval()
            zs = []
            idxs = np.arange(len(d["y"]))
            with torch.no_grad():
                for i in range(0, len(idxs), 256):
                    xo, xf, ca, xp, pa, xb, xl, la, xg, ga = _gather_batch(d, idxs[i : i + 256], device, need_bev=(fl["use_lid"] and drop_mod != "lid"))
                    if zero_obj_cols:
                        xo[..., list(zero_obj_cols)] = 0.0
                    if zero_frm_cols:
                        xf[..., list(zero_frm_cols)] = 0.0
                    if gauss_std > 0.0:
                        xo = xo + torch.randn_like(xo) * gauss_std
                        xf = xf + torch.randn_like(xf) * gauss_std
                        xp = xp + torch.randn_like(xp) * gauss_std
                    with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=(device == "cuda")):
                        zs.append(mdl(
                            xo, xf, ca, xp, pa, xb, xl, la, xg, ga,
                            use_cam=(fl["use_cam"] and drop_mod != "cam"),
                            use_pwr=(fl["use_pwr"] and drop_mod != "pwr"),
                            use_lid=(fl["use_lid"] and drop_mod != "lid"),
                            use_gps=(fl["use_gps"] and drop_mod != "gps"),
                        ).float().cpu().numpy())
            ps.append(_apply_platt(np.concatenate(zs, axis=0), ck["cal"]["a"], ck["cal"]["b"]))
            del mdl
        return np.mean(ps, axis=0), thrs_0

    ckpts_win = [OUT_DIR / f"{full_winner_name}_s{sd}.pt" for sd in (0, 1, 2)]
    p_va_ens, th0 = _eval_ckpt_perturbed(va, ckpts_win, 0.0, None)
    p_te_clean, _ = _eval_ckpt_perturbed(te, ckpts_win, 0.0, None)
    for fname, d_s, p_s in (("p26_finalist_val_preds.npz", va, p_va_ens), ("p26_finalist_test_preds.npz", te, p_te_clean)):
        buf_p = io.BytesIO(); np.savez_compressed(buf_p, y_true=d_s["y"], probs=p_s, sid=d_s["sid"])
        atomic_write_bytes(buf_p.getvalue(), OUT_DIR / fname)

    # Exact row-aligned Paired Block-Bootstrap vs Phase 22 MM6 Gated-TCN & Phase 25 Cam MS-Attn (both T=10 -> align to T=27 rows)
    paired_baselines = {}
    te_idx_t10_to_t27 = []
    off10 = 0
    for ep_df, vi27 in te["ep_meta"]:
        L = len(ep_df)
        blk = ep_df["blocked"].to_numpy(int)
        y_ep = ep_df[list(REAL_HORIZON_COLS)].to_numpy(np.float32)
        w10 = np.arange(9, L)
        vi10 = w10[(blk[w10] == 0) & (~np.isnan(y_ep[w10]).all(axis=1))]
        pos_map = {int(v): off10 + idx for idx, v in enumerate(vi10)}
        te_idx_t10_to_t27.extend([pos_map[int(v)] for v in vi27 if int(v) in pos_map])
        off10 += len(vi10)
    idx_align = np.asarray(te_idx_t10_to_t27, dtype=np.int64)
    for btag, pat in (
        ("p22_mm6_gated_tcn", "results/real_data/phase22/unified/mm6_all_gated_tcn_d48_s{s}_test_preds.npz"),
        ("p25_cam_ms_attn", "results/real_data/phase25/stage_c_camera/cam_p25_ms_attn_s{s}_test_preds.npz"),
    ):
        paths = [ROOT / pat.format(s=s) for s in (0, 1, 2)]
        if all(p.exists() for p in paths):
            zs = [np.load(p)["probs"][idx_align] for p in paths]
            y_b = np.load(paths[0])["y_true"][idx_align]
            if len(idx_align) == len(te["y"]) and np.allclose(np.nan_to_num(y_b[:, 1], -1), np.nan_to_num(te["y"][:, 1], -1)):
                p_b_ens = np.mean(zs, axis=0)
                ep_ids_te = np.concatenate([np.full(len(vi), str(ep["episode_id"].iloc[0]), dtype=object) for ep, vi in te["ep_meta"] if len(vi)])
                paired_baselines[btag] = {}
                for h_i, hc in enumerate(REAL_HORIZON_COLS):
                    mh = ~np.isnan(te["y"][:, h_i])
                    paired_baselines[btag][f"{hc}_vs_s0"] = paired_block_bootstrap_diff(te["y"][mh, h_i], p_te_clean[mh, h_i], zs[0][mh, h_i], episode_ids=ep_ids_te[mh], n_boot=400, seed=42)
                    paired_baselines[btag][f"{hc}_vs_ens3"] = paired_block_bootstrap_diff(te["y"][mh, h_i], p_te_clean[mh, h_i], p_b_ens[mh, h_i], episode_ids=ep_ids_te[mh], n_boot=400, seed=42)

    # Phase 9 Hysteresis dwell sweep (K=1, 2, 3) on Val & Test ensemble probabilities
    dwell_sweep = {}
    for split_k, d_s, p_s in (("val", va, p_va_ens), ("test", te, p_te_clean)):
        raw_eps = []
        pos = 0
        for ep_df, widx in d_s["ep_meta"]:
            k = len(widx)
            pe = np.zeros(len(ep_df), dtype=np.float32)
            blk_ep = (ep_df["blocked"].to_numpy(int) == 1)
            if k > 0:
                pe[widx] = p_s[pos : pos + k, 1]; pe[blk_ep] = 0.0; pos += k
            raw_eps.append((ep_df["t_sec"].to_numpy(np.float64), pe, blk_ep))
        dwell_sweep[split_k] = {
            f"k{ck_k}": event_level_handoff_summary(
                [(t_s, _causal_confirm_risk(pe, float(th0[1]), ck_k), blk_ep) for t_s, pe, blk_ep in raw_eps],
                cfg=HandoffConfig(risk_threshold=float(th0[1])),
            )
            for ck_k in (1, 2, 3)
        }

    for tag_r, gstd, dmod, zobj, zfrm in (
        ("clean", 0.0, None, (), ()),
        ("jitter_0.10", 0.10, None, (), ()),
        ("jitter_0.25", 0.25, None, (), ()),
        ("drop_power", 0.0, "pwr", (), ()),
        ("drop_lidar", 0.0, "lid", (), ()),
        ("drop_cam", 0.0, "cam", (), ()),
        ("ablate_geom_corr", 0.0, None, (17, 18, 19, 24, 26), tuple(range(0, 9)) + (15,)),
        ("ablate_vel_tti", 0.0, None, (12, 13, 14, 15, 16, 20, 21, 22, 23, 25), (5, 6, 7, 12, 13, 14, 16)),
        ("ablate_track_cont", 0.0, None, (11, 25), (18,)),
        ("ablate_opt_flow", 0.0, None, (), tuple(i for i in (20, 21, 22, 23, 39) if i < tr["dims"]["frm"])),
    ):
        p_te_r, _ = _eval_ckpt_perturbed(te, ckpts_win, gstd, dmod, zobj, zfrm)
        m1 = ~np.isnan(te["y"][:, 1])
        robustness[tag_r] = {
            "test_y1": classification_summary(te["y"][m1, 1], p_te_r[m1, 1], threshold=th0[1]),
            "test_s21_day_y1": classification_summary(te["y"][(te["sid"] == 21) & m1, 1], p_te_r[(te["sid"] == 21) & m1, 1], threshold=th0[1]),
            "test_s24_night_y1": classification_summary(te["y"][(te["sid"] == 24) & m1, 1], p_te_r[(te["sid"] == 24) & m1, 1], threshold=th0[1]),
        }
        print(f"  [Robust {tag_r:18s}] Test y1={robustness[tag_r]['test_y1']['pr_auc']:.4f} (s21_Day={robustness[tag_r]['test_s21_day_y1']['pr_auc']:.4f}, s24_Night={robustness[tag_r]['test_s24_night_y1']['pr_auc']:.4f})", flush=True)

    # ONE-SHOT LOCKED HOLDOUT [18, 29]
    locked_holdout = {"evaluated": False}
    if args.eval_locked_holdout:
        if all((OBJ_CACHE / f"dets_yolov8s_s{s}.npz").exists() for s in (18, 29)):
            print("\n=== ONE-SHOT LOCKED HOLDOUT EVALUATION ON UNBURNED [18, 29] ===", flush=True)
            ho = _build_mm_traj_bundle([18, 29], corridors, stats=tr["stats"], T=27)
            p_ho_ens, th0 = _eval_ckpt_perturbed(ho, ckpts_win, 0.0, None)
            p_ho_cam, th_cam = _eval_ckpt_perturbed(ho, [OUT_DIR / f"p11_2_cam_traj_only_s{sd}.pt" for sd in (0, 1, 2)], 0.0, None)
            locked_holdout = {
                "evaluated": True,
                "scenarios": [18, 29],
                "note": "Evaluated ONCE on frozen MM6-trained checkpoints (zero tuning or training on s18/s29).",
                "full_geom_fusion": _eval_bundle(ho["y"], p_ho_ens, ho["sid"], ho["ep_meta"], th0, do_boot=True),
                "cam_traj_only": _eval_bundle(ho["y"], p_ho_cam, ho["sid"], ho["ep_meta"], th_cam, do_boot=True),
            }
            print(f"  [LOCKED HOLDOUT s18+s29 Full] y05={locked_holdout['full_geom_fusion']['by_horizon']['y_0.5']['pr_auc']:.4f}, "
                  f"y1={locked_holdout['full_geom_fusion']['by_horizon']['y_1']['pr_auc']:.4f}, "
                  f"y2={locked_holdout['full_geom_fusion']['by_horizon']['y_2']['pr_auc']:.4f} | "
                  f"s18={locked_holdout['full_geom_fusion']['per_scenario_y1']['s18']['pr_auc']:.4f}, "
                  f"s29={locked_holdout['full_geom_fusion']['per_scenario_y1']['s29']['pr_auc']:.4f}", flush=True)
            append_ledger_row(LEDGER, exp_id="p26_locked_holdout_18_29", config={"winner": full_winner_name}, seed=999, split="locked_holdout_18_29",
                              metrics={"y1_pr_auc": locked_holdout["full_geom_fusion"]["by_horizon"]["y_1"]["pr_auc"], "s18_y1": locked_holdout["full_geom_fusion"]["per_scenario_y1"]["s18"]["pr_auc"], "s29_y1": locked_holdout["full_geom_fusion"]["per_scenario_y1"]["s29"]["pr_auc"]},
                              notes="One-shot zero-leakage locked holdout [18, 29]", repo_root=ROOT)
        else:
            locked_holdout = {"evaluated": False, "reason": "dets_yolov8s_s18/s29.npz not yet cached"}

    out = {
        "phase9_dwell_sweep": dwell_sweep,
        "phase10_loss_tolerance_cal": [{k: v for k, v in r.items() if not k.startswith("_")} for r in p10_runs],
        "phase10_val_winner": best_p10["tag"],
        "phase11_7subsets": [{k: v for k, v in r.items() if not k.startswith("_")} for r in subset_runs],
        "phase11_multiseed": multiseed,
        "finalist_name": full_winner_name,
        "phase12_robustness": robustness,
        "paired_vs_baselines_test": paired_baselines,
        "phase12_locked_holdout_18_29": locked_holdout,
    }
    atomic_write_json(out, OUT_DIR / "phase9_to_12_results.json")
    print(f"\nSaved {OUT_DIR / 'phase9_to_12_results.json'}", flush=True)


if __name__ == "__main__":
    main()
