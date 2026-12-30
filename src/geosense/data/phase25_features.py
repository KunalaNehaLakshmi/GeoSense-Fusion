"""Phase 25 Strictly Causal Feature Engineering (Power-64 RF Physics & Camera Temporal Continuity).

Every feature and sequence channel is strictly causal (uses only t' <= t within a continuous episode)
and invariant to sampling cadence (dt_s normalized) and deployment power scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .phase24_features import (
    POWER64_ENG_COLS,
    VISION_P24_EXTRA_COLS,
    compute_causal_power64,
    compute_episode_dt_s,
    enrich_vision_temporal_continuity,
)

POWER64_P25_EXTRA_COLS: tuple[str, ...] = (
    "p64_ema_rel_atten",
    "p64_beam_entropy_norm",
    "p64_entropy_slope_s",
    "p64_top3_jaccard_lag3",
    "p64_cross_beam_corr5",
    "p64_sudden_dropout_ratio",
    "p64_asym_slope_s",
    "p64_best_beam_var5",
)

POWER64_P25_COLS: tuple[str, ...] = POWER64_ENG_COLS + POWER64_P25_EXTRA_COLS

VISION_P25_ONLY_EXTRA_COLS: tuple[str, ...] = (
    "vis_accel_closing_s",
    "vis_center_tti_smooth",
    "vis_det_streak_s",
    "vis_area_growth_ratio",
    "vis_center_edge_ratio",
    "vis_veh_dominance",
    "vis_occ_slope_s",
)

VISION_P25_ALL_EXTRA_COLS: tuple[str, ...] = VISION_P24_EXTRA_COLS + VISION_P25_ONLY_EXTRA_COLS


def compute_causal_power64_p25(
    pwr64: np.ndarray,
    dt_s: np.ndarray,
    pwr_valid: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute Phase 25 25-column causal RF features and (L, 5, 64) tensor for ONE episode.

    Channels in seq64_p25 (L, 5, 64):
      0: trailing 20-step beam log relative attenuation (/3)
      1: finite valid beam mask in {0, 1}
      2: time-normalized per-beam d(log_p)/dt (/10)
      3: normalized spatial beam pattern p_b / (p_max + eps) in [0, 1]
      4: causal EWMA (span=20) local log relative deviation (/3)
    """
    eng24, seq24 = compute_causal_power64(pwr64, dt_s, pwr_valid)
    p = np.asarray(pwr64, dtype=np.float32)
    L, B = p.shape
    dt = np.clip(np.asarray(dt_s, dtype=np.float32), 0.02, 0.5)
    row_ok = (np.asarray(pwr_valid, dtype=np.float32) > 0.5) if pwr_valid is not None else np.isfinite(p).any(axis=1)
    valid_beam = np.isfinite(p) & row_ok[:, None]
    eps = 1e-5

    p_zero = np.where(valid_beam, np.maximum(p, 0.0), 0.0).astype(np.float64)
    p_max = np.max(p_zero, axis=1)
    p_safe = np.where(valid_beam, np.maximum(p_zero, eps), np.nan)

    # Channel 3: spatial beam pattern normalized by instantaneous max power
    rank_pat = np.where(valid_beam, p_zero / np.maximum(p_max[:, None], eps), 0.0)

    # Channel 4: causal EWMA baseline deviation per beam
    df_p = pd.DataFrame(p_safe)
    ema20 = df_p.ewm(span=20, min_periods=1, adjust=False).mean().ffill().fillna(eps).to_numpy(dtype=np.float64)
    ema_dev = np.where(valid_beam, np.clip(np.log(np.maximum(p_zero, eps) / np.maximum(ema20, eps)), -6.0, 2.0), 0.0)

    seq25 = np.zeros((L, 5, B), dtype=np.float32)
    seq25[:, :3, :] = seq24
    seq25[:, 3, :] = np.clip(rank_pat, 0.0, 1.0).astype(np.float32)
    seq25[:, 4, :] = (ema_dev / 3.0).astype(np.float32)

    # Extra 8 causal RF physics features
    pmax_ema20 = pd.Series(np.where(row_ok, np.maximum(p_max, eps), np.nan)).ewm(span=20, min_periods=1, adjust=False).mean().ffill().fillna(eps).to_numpy(dtype=np.float64)
    ema_rel_atten = np.where(row_ok, np.clip(np.log(np.maximum(p_max, eps) / np.maximum(pmax_ema20, eps)), -6.0, 2.0), 0.0)

    # Normalized beam distribution entropy & rate of change
    ps = np.maximum(p_zero.sum(axis=1, keepdims=True), eps)
    prob = p_zero / ps
    with np.errstate(divide="ignore", invalid="ignore"):
        log_pr = np.where(prob > 1e-12, np.log(prob), 0.0)
    n_val = np.maximum(valid_beam.sum(axis=1), 2)
    ent = np.where(row_ok, -(prob * log_pr).sum(axis=1) / np.log(n_val), 0.0)
    ent_slope = np.zeros(L, dtype=np.float64)
    if L > 1:
        ent_slope[1:] = np.clip((ent[1:] - ent[:-1]) / dt[1:], -10.0, 10.0) * (row_ok[1:] & row_ok[:-1])

    # Top-3 beam set Jaccard similarity against t-3 (detects beam switching / multipath disruption)
    top3_idx = np.argsort(p_zero, axis=1)[:, -3:]
    top3_jac3 = np.ones(L, dtype=np.float64)
    for t in range(3, L):
        if row_ok[t] and row_ok[t - 3]:
            a_set = set(top3_idx[t].tolist())
            b_set = set(top3_idx[t - 3].tolist())
            top3_jac3[t] = len(a_set & b_set) / max(len(a_set | b_set), 1)

    # Cross-beam temporal correlation over neighbor beams [b*-1, b*, b*+1] in trailing 5 steps
    best_b = np.argmax(p_zero, axis=1)
    left_b = (best_b - 1) % B
    right_b = (best_b + 1) % B
    rows = np.arange(L)
    s_center = np.log(np.maximum(p_zero[rows, best_b], eps))
    s_lr = 0.5 * (np.log(np.maximum(p_zero[rows, left_b], eps)) + np.log(np.maximum(p_zero[rows, right_b], eps)))
    cb_corr = pd.Series(s_center).rolling(5, min_periods=3).corr(pd.Series(s_lr)).fillna(0.0).clip(-1.0, 1.0).to_numpy(dtype=np.float64)
    cb_corr = np.where(row_ok & np.isfinite(cb_corr), cb_corr, 0.0)

    # Sudden >3 dB beam dropout ratio relative to t-2 (power ratio < 0.5)
    drop_ratio = np.zeros(L, dtype=np.float64)
    if L > 2:
        both2 = valid_beam[2:] & valid_beam[:-2]
        is_drop = both2 & (p_zero[2:] < 0.5 * np.maximum(p_zero[:-2], eps))
        drop_ratio[2:] = np.where(row_ok[2:], is_drop.sum(axis=1) / np.maximum(both2.sum(axis=1), 1), 0.0)

    # Diffraction asymmetry velocity
    asym = eng24["p64_adj_asym"].to_numpy(dtype=np.float64)
    asym_slope = np.zeros(L, dtype=np.float64)
    if L > 1:
        asym_slope[1:] = np.clip((asym[1:] - asym[:-1]) / dt[1:], -20.0, 20.0) * (row_ok[1:] & row_ok[:-1])

    # Best-beam rolling variance (W=5 causal)
    best_var5 = pd.Series(best_b / 63.0).rolling(5, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float64)
    best_var5 = np.where(row_ok, best_var5, 0.0)

    out_df = eng24.copy()
    out_df["p64_ema_rel_atten"] = ema_rel_atten.astype(np.float32)
    out_df["p64_beam_entropy_norm"] = ent.astype(np.float32)
    out_df["p64_entropy_slope_s"] = ent_slope.astype(np.float32)
    out_df["p64_top3_jaccard_lag3"] = top3_jac3.astype(np.float32)
    out_df["p64_cross_beam_corr5"] = cb_corr.astype(np.float32)
    out_df["p64_sudden_dropout_ratio"] = drop_ratio.astype(np.float32)
    out_df["p64_asym_slope_s"] = asym_slope.astype(np.float32)
    out_df["p64_best_beam_var5"] = best_var5.astype(np.float32)
    return out_df, seq25


def enrich_vision_p25_features(ep: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal Phase 25 vision kinematics, onset-vs-density contrast, TTI, and persistence."""
    g = enrich_vision_temporal_continuity(ep)
    n = len(g)
    dt = compute_episode_dt_s(g["t_sec"].to_numpy(np.float64) if "t_sec" in g else np.arange(n) * 0.1)
    cam_ok = g["cam_ok"].to_numpy(np.float32) if "cam_ok" in g else np.ones(n, dtype=np.float32)

    # 1. Causal closing acceleration (/s^2 equivalent scaled)
    closing = g["vis_closing_per_s"].to_numpy(np.float32)
    acc = np.zeros(n, dtype=np.float32)
    if n > 1:
        acc[1:] = np.clip((closing[1:] - closing[:-1]) / dt[1:], -10.0, 10.0)
    g["vis_accel_closing_s"] = (acc * cam_ok).astype(np.float32)

    # 2. Smooth stabilized TTI using causal area expansion
    area_ema3 = g["vis_area_ema3"].to_numpy(np.float32)
    d_area_s = np.zeros(n, dtype=np.float32)
    if n > 1:
        d_area_s[1:] = (area_ema3[1:] - area_ema3[:-1]) / dt[1:]
    tti = np.where(d_area_s > 1e-4, np.clip(area_ema3 / np.maximum(d_area_s, 1e-4), 0.0, 10.0) / 10.0, 0.0)
    g["vis_center_tti_smooth"] = (tti * cam_ok).astype(np.float32)

    # 3. Causal object presence duration streak (seconds), soft reset on 2+ missed frames
    has_det = ((g["yolo_n_det"].to_numpy(np.float32) > 0) & (cam_ok > 0.5)).astype(np.float32)
    streak = np.zeros(n, dtype=np.float32)
    cur, miss = 0.0, 0
    for i in range(n):
        if has_det[i] > 0.5:
            cur += float(dt[i])
            miss = 0
        else:
            miss += 1
            if miss > 2:
                cur = 0.0
        streak[i] = min(cur, 10.0) / 10.0
    g["vis_det_streak_s"] = (streak * cam_ok).astype(np.float32)

    # 4. Onset vs traffic-density separation: short EMA area vs long causal background EMA15
    pos_area = np.maximum(g["yolo_center_area"].to_numpy(np.float32), 0.0) * cam_ok
    a3_pos = pd.Series(pos_area).ewm(span=3, min_periods=1, adjust=False).mean().to_numpy(np.float32)
    a15_pos = pd.Series(pos_area).ewm(span=15, min_periods=1, adjust=False).mean().to_numpy(np.float32)
    g["vis_area_growth_ratio"] = (np.clip(np.log((a3_pos + 1e-4) / (a15_pos + 1e-4)), -4.0, 4.0) * cam_ok).astype(np.float32)

    # 5. Center vs edge optical-flow ratio & vehicle fraction & occlusion velocity
    fc = g["vis_flow_center"].to_numpy(np.float32)
    fe = g["vis_flow_edge"].to_numpy(np.float32)
    g["vis_center_edge_ratio"] = (np.clip(fc / np.maximum(fe, 1e-3), 0.0, 5.0) * cam_ok).astype(np.float32)
    n_det = g["yolo_n_det"].to_numpy(np.float32)
    n_veh = g["yolo_veh_cnt"].to_numpy(np.float32) if "yolo_veh_cnt" in g else np.zeros(n, dtype=np.float32)
    g["vis_veh_dominance"] = (np.where(n_det > 1e-6, np.clip(n_veh / np.maximum(n_det, 1e-4), 0.0, 1.0), 0.0) * cam_ok).astype(np.float32)

    occ = g["vis_occ_ema3"].to_numpy(np.float32)
    occ_slope = np.zeros(n, dtype=np.float32)
    if n > 1:
        occ_slope[1:] = np.clip((occ[1:] - occ[:-1]) / dt[1:], -10.0, 10.0)
    g["vis_occ_slope_s"] = (occ_slope * cam_ok).astype(np.float32)
    return g
