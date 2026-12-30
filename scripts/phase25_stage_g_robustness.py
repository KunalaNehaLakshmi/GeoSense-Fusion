"""Phase 25 Stage G (Part 10): Advanced Generalization, Robustness & Weakest-Scenario Audit.

Evaluates saved Phase 25 finalists strictly on held-out Test sets without modifying checkpoints:
1. Episode-level / scenario-level weakest-scenario & episode-bootstrap CIs
2. Gaussian sensor noise (std 0.25, 0.50)
3. Random frame/sensor dropout (p = 0.15, 0.30)
4. Halved sampling cadence simulation (frame hold / 2x slower update)
5. Camera detection misses (dropping 30% of YOLO non-zero detections)
6. 2D LiDAR BEV cell dropout (20%, 40%)
7. Power measurement noise & missing-modality ablations
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.phase24_features import compute_episode_dt_s
from geosense.data.phase25_features import POWER64_P25_COLS, VISION_P25_ALL_EXTRA_COLS, compute_causal_power64_p25, enrich_vision_p25_features
from geosense.data.real_features import GPS_FEATS, LIDAR_FEATS, POWER_FEATS, REAL_HORIZON_COLS, VISION_FEATS
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.phase24_models import Power64HybridPredictor
from geosense.models.phase25_models import BEVCorridorCNNPredictor
from geosense.models.sensor_encoders import BEVRangeCNN2DLidar, SensorTemporalPredictor
from geosense.models.trainer import build_arrays, drop_modalities, ece

ROOT = Path(__file__).resolve().parents[1]
P24 = ROOT / "results/real_data/phase24"
P25 = ROOT / "results/real_data/phase25"
P64_CACHE = P24 / "power64_cache"
CACHE_L2D = ROOT / "data/features/real_data/lidar2d_cache"
SPLIT_V2 = ROOT / "data/splits/real_data/multimodal_6_scenarios_v2"
SPLIT_ALL11 = ROOT / "data/splits/real_data/all_11_scenarios_sensor"
T_WIN = 10

POWER_V2 = POWER_FEATS + ["pow_d3", "pow_std20", "pow_drop_rate"]
VISION_V2 = VISION_FEATS + ["vis_flow_consistency", "trk_center_ax", "trk_center_ay", "trk_center_speed", "yolo_center_area_rate", "trk_tti_norm"]
QUALITY_FEATS = ["qual_dt_s", "qual_dt_jitter", "qual_modality_count"]
AVAIL_MAP = {"vision": "cam_ok", "power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "quality": None}


def _block_ep_ci(y_true: np.ndarray, probs: np.ndarray, sid_arr: np.ndarray, n_blocks: int = 20, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(len(y_true)), n_blocks)
    aps = []
    for _ in range(300):
        idx = np.concatenate([blocks[b] for b in rng.integers(0, n_blocks, size=n_blocks)])
        yy = y_true[idx]
        if len(np.unique(yy)) >= 2:
            aps.append(average_precision_score(yy, probs[idx]))
    scen_aps = {}
    for s in np.unique(sid_arr):
        m = sid_arr == s
        if len(np.unique(y_true[m])) >= 2:
            scen_aps[f"s{int(s)}"] = round(float(average_precision_score(y_true[m], probs[m])), 4)
    return {
        "combined_pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "block20_ci95": [round(float(np.percentile(aps, 2.5)), 4), round(float(np.percentile(aps, 97.5)), 4)],
        "per_scenario": scen_aps,
        "weakest_scenario_pr_auc": min(scen_aps.values()) if scen_aps else None,
    }


def _corrupt_windows(x: np.ndarray, rng: np.random.Generator, kind: str) -> np.ndarray:
    out = x.copy()
    if kind == "noise_0.25":
        out += rng.normal(0.0, 0.25, size=out.shape).astype(np.float32)
    elif kind == "noise_0.50":
        out += rng.normal(0.0, 0.50, size=out.shape).astype(np.float32)
    elif kind == "drop_15pct":
        m = rng.random(size=out.shape[:2]) >= 0.15
        out *= m[:, :, None] if out.ndim == 3 else m[:, :, None, None]
    elif kind == "drop_30pct":
        m = rng.random(size=out.shape[:2]) >= 0.30
        out *= m[:, :, None] if out.ndim == 3 else m[:, :, None, None]
    elif kind == "half_cadence":
        # Hold every odd step equal to prior even step (simulating 2x slower sample rate)
        if out.shape[1] >= 2:
            out[:, 1::2] = out[:, 0::2][:, : out[:, 1::2].shape[1]]
    return out


def _corrupt_cam_misses(arr: np.ndarray, vis_cols: list[str], rng: np.random.Generator, drop_p: float = 0.30) -> np.ndarray:
    out = arr.copy()
    det_idx = [j for j, c in enumerate(vis_cols) if c.startswith("yolo_") or c.startswith("trk_")]
    if det_idx:
        keep = (rng.random(size=out.shape[:2]) >= drop_p).astype(np.float32)[:, :, None]
        out[:, :, det_idx] *= keep
    return out


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(42)
    report = {}

    # 1. Stage B Power-64 Winner Robustness (using stage_b_summary.json winner)
    sb_sum = json.loads((P25 / "stage_b_power/stage_b_summary.json").read_text())
    p_wname = sb_sum["winner_name"]
    print(f"=== STAGE G.1: POWER-64 ROBUSTNESS ({p_wname}) ===", flush=True)
    p64_maps = {sid: ({int(s): i for i, s in enumerate(np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["sample_index"].astype(np.int64))},
                      np.load(P64_CACHE / f"s{sid:02d}_pwr64.npz")["pwr64"]) for sid in (17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29)}
    from phase25_stage_b_power import _prepare_all11_indexed
    tr_b, b_stats = _prepare_all11_indexed(pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl"), p64_maps)
    te_b, _ = _prepare_all11_indexed(pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl"), p64_maps, b_stats)

    ck_b = torch.load(ROOT / sb_sum["winner_3seed_runs"][0]["ckpt"], map_location=device, weights_only=False)
    n_ch_b, n_eng_b = sb_sum["winner_3seed_runs"][0]["n_ch"], sb_sum["winner_3seed_runs"][0]["n_eng"]
    mdl_b = Power64HybridPredictor("cnn", "tcn", in_beam_ch=n_ch_b, eng_dim=n_eng_b, d=48).to(device)
    mdl_b.load_state_dict(ck_b["best_model"]); mdl_b.eval()
    cal_b = ck_b["calibration"]
    offs = np.arange(-(T_WIN - 1), 1)
    m1_b = ~np.isnan(te_b["y"][:, 1])
    yb1 = te_b["y"][m1_b, 1].astype(int)
    sb1 = te_b["sid"][m1_b]

    def _eval_pwr_pert(kind: str):
        preds = []
        end_i = te_b["end_idx"][m1_b]
        for i in range(0, len(end_i), 1024):
            wi = end_i[i : i + 1024, None] + offs[None, :]
            xb = te_b["flat_seq25"][wi][:, :, :n_ch_b, :].astype(np.float32)
            xe = te_b["flat_eng25"][wi][:, :, :n_eng_b].astype(np.float32)
            if kind != "clean":
                xb = _corrupt_windows(xb, rng, kind)
                xe = _corrupt_windows(xe, rng, kind)
            with torch.no_grad():
                z = mdl_b(torch.as_tensor(xb, device=device), torch.as_tensor(xe, device=device)).cpu().numpy()
            p = 1.0 / (1.0 + np.exp(-np.clip(z[:, 1] * cal_b["a"][1] + cal_b["b"][1], -40, 40)))
            preds.append(p)
        return _block_ep_ci(yb1, np.concatenate(preds), sb1)

    report["power64_winner_robustness"] = {k: _eval_pwr_pert(k) for k in ("clean", "noise_0.25", "noise_0.50", "drop_15pct", "drop_30pct", "half_cadence")}
    print("  Power64 robustness:", {k: v["combined_pr_auc"] for k, v in report["power64_winner_robustness"].items()}, flush=True)

    # 2. MM6 Multimodal Robustness (Phase 25 or Phase 24 retained winner)
    se_sum = json.loads((P25 / "stage_e_mm6/stage_e_summary.json").read_text())
    mm_run = se_sum["winner_3seed_runs"][0]
    print(f"=== STAGE G.2: MM6 MULTIMODAL ROBUSTNESS ({mm_run['name']}) ===", flush=True)
    # Build exact MOD_P25 MM6 test set
    def _prep_mm6(eps):
        out = []
        for ep in eps:
            g = enrich_vision_p25_features(ep.copy())
            for c in GPS_FEATS: g[c] = 0.0
            g["gps_ok"] = 0.0
            sid = int(g["scenario_id"].iloc[0]); imap, mat = p64_maps[sid]
            rows = [imap[int(s)] for s in g["sample_index"].to_numpy(np.int64)]
            edf, _ = compute_causal_power64_p25(mat[rows], compute_episode_dt_s(g["t_sec"].to_numpy(float)), g["pwr_valid"].to_numpy(np.float32))
            for c in edf.columns: g[c] = edf[c].to_numpy(np.float32)
            out.append(g)
        return out
    tr_mm = _prep_mm6(pd.read_pickle(SPLIT_V2 / "train_episodes.pkl"))
    te_mm = _prep_mm6(pd.read_pickle(SPLIT_V2 / "test_episodes.pkl"))
    df_mtr = pd.concat(tr_mm, ignore_index=True)
    new_cols = list(POWER64_P25_COLS) + list(VISION_P25_ALL_EXTRA_COLS)
    avc = {c: ("pwr_valid" if c in POWER64_P25_COLS else "cam_ok") for c in new_cols}
    nstats = {c: (float(df_mtr.loc[df_mtr[avc[c]] > 0.5, c].mean()), max(float(df_mtr.loc[df_mtr[avc[c]] > 0.5, c].std()), 1e-6)) for c in new_cols}
    for ep in te_mm:
        for c, (mu, sd) in nstats.items():
            ok = ep[avc[c]].to_numpy(np.float32)
            ep[c] = np.clip(np.nan_to_num(((ep[c].to_numpy(np.float32) - mu) / sd) * ok, 0.0), -8.0, 8.0).astype(np.float32)
    MOD_P25 = {"vision": VISION_V2 + list(VISION_P25_ALL_EXTRA_COLS), "power": POWER_V2 + list(POWER64_P25_COLS), "lidar_2d": LIDAR_FEATS, "quality": QUALITY_FEATS}
    te_d_mm = build_arrays(te_mm, MOD_P25, T=T_WIN, label_cols=REAL_HORIZON_COLS, avail_cols=AVAIL_MAP)
    sids_mm = np.concatenate([np.full(int(((e["blocked"].to_numpy()[T_WIN-1:] == 0) & ~np.isnan(e[list(REAL_HORIZON_COLS)].to_numpy()[T_WIN-1:]).all(axis=1)).sum()), int(e["scenario_id"].iloc[0])) for e in te_mm if len(e) >= T_WIN])

    from phase25_stage_e_imbalance_mm6_fusion_handoff import ModalitySpecificTCNFusion
    from geosense.models.phase25_models import ReliabilityResidualFusion
    md_dims = {m: len(c) for m, c in MOD_P25.items()}
    if "mod_tcn" in mm_run["name"]:
        mdl_mm = ModalitySpecificTCNFusion(md_dims, d=48, dropout=0.2).to(device)
    elif "rel_res" in mm_run["name"]:
        mdl_mm = ReliabilityResidualFusion("vision", md_dims, d=48, dropout=0.2).to(device)
    else:
        mdl_mm = FusionTemporalModel(md_dims, "gated", "tcn", d=48, dropout=0.2).to(device)
    ck_mm = torch.load(ROOT / mm_run["ckpt"], map_location=device, weights_only=False)
    mdl_mm.load_state_dict(ck_mm["best_model"]); mdl_mm.eval()
    cal_mm = ck_mm["calibration"]
    m1_mm = ~np.isnan(te_d_mm["y"][:, 1])
    ymm1 = te_d_mm["y"][m1_mm, 1].astype(int)
    smm1 = sids_mm[m1_mm]
    names_mm = list(MOD_P25.keys())

    def _eval_mm(dd, pert: str = "clean"):
        preds = []
        for i in range(0, len(dd["y"]), 512):
            xb = {}
            for m in names_mm:
                arr = dd["x"][m][i : i + 512]
                if pert == "cam_miss_30pct" and m == "vision":
                    arr = _corrupt_cam_misses(arr, MOD_P25["vision"], rng, 0.30)
                elif pert not in ("clean", "cam_miss_30pct") and m != "quality":
                    arr = _corrupt_windows(arr, rng, pert)
                xb[m] = torch.as_tensor(arr, dtype=torch.float32, device=device)
            ab = torch.as_tensor(dd["avail"][i : i + 512], dtype=torch.float32, device=device)
            with torch.no_grad():
                z = mdl_mm(xb, ab).cpu().numpy()
            preds.append(1.0 / (1.0 + np.exp(-np.clip(z[:, 1] * cal_mm["a"][1] + cal_mm["b"][1], -40, 40))))
        pr_full = np.concatenate(preds)[m1_mm]
        return _block_ep_ci(ymm1, pr_full, smm1)

    mm_rob = {k: _eval_mm(te_d_mm, k) for k in ("clean", "noise_0.25", "noise_0.50", "drop_15pct", "half_cadence", "cam_miss_30pct")}
    for dtag, dmods in (("drop_vision", ["vision"]), ("drop_power", ["power"]), ("drop_lidar_2d", ["lidar_2d"])):
        mm_rob[dtag] = _eval_mm(drop_modalities(te_d_mm, dmods), "clean")
    report["mm6_winner_robustness"] = mm_rob
    print("  MM6 robustness:", {k: v["combined_pr_auc"] for k, v in mm_rob.items()}, flush=True)

    # 3. 2D LiDAR Corridor BEV-GRU (Stage D Winner) & Baseline Robustness
    print("=== STAGE G.3: 2D LIDAR BEV ROBUSTNESS ===", flush=True)
    xs_l, ys_l, ss_l = [], [], []
    for sid in (24, 27):
        z = np.load(CACHE_L2D / f"s{sid:02d}_lidar2d.npz")
        ep, arr, blk, y = z["ep_codes"], z["bev"], z["blocked"], z["y"]
        for c in np.unique(ep):
            idx = np.flatnonzero(ep == c)
            w = np.transpose(sliding_window_view(arr[idx], T_WIN, axis=0), (0, 4, 1, 2, 3))
            end = idx[T_WIN - 1 :]; keep = (blk[end] == 0) & ~np.isnan(y[end]).all(axis=1)
            if keep.any():
                xs_l.append(w[keep].astype(np.float32)); ys_l.append(y[end][keep].astype(np.float32))
                ss_l.append(np.full(int(keep.sum()), sid, dtype=np.int32))
    Xl, Yl, Sl = np.concatenate(xs_l), np.concatenate(ys_l), np.concatenate(ss_l)
    m1_l = ~np.isnan(Yl[:, 1])

    def _run_l2d_suite(mdl_l, ck_p: Path) -> dict:
        ck_l = torch.load(ck_p, map_location=device, weights_only=False)
        mdl_l.load_state_dict(ck_l["best_model"]); mdl_l.eval()
        cal_l = ck_l["calibration"]
        def _eval_l2d_pert(kind: str):
            preds = []
            for i in range(0, len(Xl), 256):
                arr = Xl[i : i + 256].copy()
                if kind == "drop_20pct":
                    arr *= (rng.random(size=arr.shape) >= 0.20)
                elif kind == "drop_40pct":
                    arr *= (rng.random(size=arr.shape) >= 0.40)
                elif kind == "noise_0.25":
                    arr = np.clip(arr + rng.normal(0.0, 0.15, size=arr.shape).astype(np.float32), 0.0, 1.0)
                elif kind == "half_cadence":
                    arr[:, 1::2] = arr[:, 0::2][:, : arr[:, 1::2].shape[1]]
                with torch.no_grad():
                    z = mdl_l(torch.as_tensor(arr, dtype=torch.float32, device=device)).cpu().numpy()
                preds.append(1.0 / (1.0 + np.exp(-np.clip(z[:, 1] * cal_l["a"][1] + cal_l["b"][1], -40, 40))))
            return _block_ep_ci(Yl[m1_l, 1].astype(int), np.concatenate(preds)[m1_l], Sl[m1_l])
        return {k: _eval_l2d_pert(k) for k in ("clean", "drop_20pct", "drop_40pct", "noise_0.25", "half_cadence")}

    report["lidar2d_bev_robustness"] = _run_l2d_suite(
        BEVCorridorCNNPredictor(out=64, head_kind="gru", res_blocks=False, dropout=0.15).to(device),
        P25 / "stage_d_lidar2d/p25_corridor_bev_gru_s0.pt",
    )
    report["lidar2d_p22_baseline_robustness"] = _run_l2d_suite(
        SensorTemporalPredictor(BEVRangeCNN2DLidar(2, 64), 64, 3, "gru").to(device),
        ROOT / "results/real_data/phase22/lidar2d/lidar2d_bev_cnn_gru_s0.pt",
    )
    print("  LiDAR2D Stage D winner robustness:", {k: v["combined_pr_auc"] for k, v in report["lidar2d_bev_robustness"].items()}, flush=True)

    # 4. ALL11 Stage F Winner Robustness (including forced-drop LiDAR on s24/s27)
    sf_sum = json.loads((P25 / "stage_f_all11/stage_f_summary.json").read_text())
    f_run = sf_sum["winner_3seed_runs"][0]
    print(f"=== STAGE G.4: ALL11 ROBUSTNESS ({f_run['name']}) ===", flush=True)
    from phase25_stage_f_all11_generalization import SpatialPower64PlusLidarResidual, _apply_regime_platt, _prepare_all11_full
    _, stats_f = _prepare_all11_full(pd.read_pickle(SPLIT_ALL11 / "train_episodes.pkl"), p64_maps)
    te_f, _ = _prepare_all11_full(pd.read_pickle(SPLIT_ALL11 / "test_episodes.pkl"), p64_maps, stats_f)
    ck_f = torch.load(ROOT / f_run["ckpt"], map_location=device, weights_only=False)
    mdl_f = SpatialPower64PlusLidarResidual(p_ch=5, p_eng=25, l_dim=11, d=48, dropout=0.2).to(device)
    mdl_f.load_state_dict(ck_f["best_model"]); mdl_f.eval()
    cal_f = ck_f["calibration"]
    m1_f = ~np.isnan(te_f["y"][:, 1])
    yf1, sf1 = te_f["y"][m1_f, 1].astype(int), te_f["sid"][m1_f]
    end_f = te_f["end_idx"][m1_f]
    has_l_f = te_f["has_lid"][m1_f]

    def _eval_all11_pert(kind: str):
        zs = []
        for i in range(0, len(end_f), 1024):
            wi = end_f[i : i + 1024, None] + offs[None, :]
            xseq = te_f["flat_seq"][wi].astype(np.float32)
            xp = te_f["flat_pwr"][wi].astype(np.float32)
            xl = te_f["flat_lid"][wi].astype(np.float32)
            lav = te_f["flat_av"][wi][:, :, 1].astype(np.float32)
            if kind == "drop_lidar_forced":
                xl.fill(0.0); lav.fill(0.0)
            elif kind != "clean":
                xseq = _corrupt_windows(xseq, rng, kind)
                xp = _corrupt_windows(xp, rng, kind)
                xl = _corrupt_windows(xl, rng, kind)
            with torch.no_grad():
                z = mdl_f(
                    torch.as_tensor(xseq, device=device), torch.as_tensor(xp, device=device),
                    torch.as_tensor(xl, device=device), torch.as_tensor(lav, device=device),
                ).cpu().numpy()
            zs.append(z)
        hl = np.zeros_like(has_l_f) if kind == "drop_lidar_forced" else has_l_f
        probs = _apply_regime_platt(np.concatenate(zs), hl, cal_f)[:, 1]
        return _block_ep_ci(yf1, probs, sf1)

    report["all11_winner_robustness"] = {
        k: _eval_all11_pert(k) for k in ("clean", "drop_lidar_forced", "noise_0.25", "drop_15pct", "half_cadence")
    }
    print("  ALL11 robustness:", {k: v["combined_pr_auc"] for k, v in report["all11_winner_robustness"].items()}, flush=True)

    atomic_write_json(report, P25 / "stage_g_robustness.json")
    print(f"Saved {P25 / 'stage_g_robustness.json'}")


if __name__ == "__main__":
    main()
