"""Phase 26 Causal Power-64 Denoising, Neighbor-Beam Physics & 2D-LiDAR Corridor Motion Features.

All features are strictly causal (computed solely from indices <= t within a single contiguous episode),
and safe under missing/invalid sensor rows (`pwr_valid == 0` or `lid_ok == 0`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .phase25_features import POWER64_P25_COLS, compute_causal_power64_p25

POWER64_P26_EXTRA_COLS: tuple[str, ...] = (
    "p64_smooth_rel_atten",
    "p64_smooth_ema_d1",
    "p64_outlier_spike_flag",
    "p64_nbr_left_ratio",
    "p64_nbr_right_ratio",
    "p64_nbr_asym",
    "p64_nbr_energy_drift",
    "p64_beam_ang_spread",
)

POWER64_P26_COLS: tuple[str, ...] = POWER64_P25_COLS + POWER64_P26_EXTRA_COLS

LIDAR_TEMP_EXTRA_COLS: tuple[str, ...] = (
    "lid_p26_bev_delta_mean",
    "lid_p26_bev_delta_max",
    "lid_p26_corridor_occ_3m",
    "lid_p26_corridor_occ_6m",
    "lid_p26_corridor_occ_delta",
    "lid_p26_min_range_rate_s",
)


def compute_causal_power64_p26(
    pwr64: np.ndarray,
    dt_s: np.ndarray,
    pwr_valid: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute Phase 26 33-column causal RF physics features and (L, 7, 64) beam sequence tensor."""
    eng25, seq25 = compute_causal_power64_p25(pwr64, dt_s, pwr_valid)
    p = np.asarray(pwr64, dtype=np.float32)
    L, B = p.shape
    dt = np.clip(np.asarray(dt_s, dtype=np.float32), 0.02, 0.5)
    row_ok = (np.asarray(pwr_valid, dtype=np.float32) > 0.5) if pwr_valid is not None else np.isfinite(p).any(axis=1)
    valid_beam = np.isfinite(p) & row_ok[:, None]
    eps = 1e-5

    p_zero = np.where(valid_beam, np.maximum(p, 0.0), 0.0).astype(np.float64)
    p_max = np.max(p_zero, axis=1)
    p_safe = np.where(valid_beam, np.maximum(p_zero, eps), np.nan)
    df_p = pd.DataFrame(p_safe)

    # Channel 5: causal 3-step rolling median denoised log-power relative to causal EMA20
    med3 = df_p.rolling(3, min_periods=1).median().ffill().fillna(eps).to_numpy(dtype=np.float64)
    ema20 = df_p.ewm(span=20, min_periods=1, adjust=False).mean().ffill().fillna(eps).to_numpy(dtype=np.float64)
    med_rel = np.where(valid_beam, np.clip(np.log(np.maximum(med3, eps) / np.maximum(ema20, eps)), -6.0, 2.0), 0.0)

    # Channel 6: causal EMA(span=5) temporal log-derivative per beam
    ema5 = df_p.ewm(span=5, min_periods=1, adjust=False).mean().ffill().fillna(eps).to_numpy(dtype=np.float64)
    log_ema5 = np.log(np.maximum(ema5, eps))
    d1_ema5 = np.zeros_like(log_ema5, dtype=np.float64)
    if L > 1:
        both = valid_beam[1:] & valid_beam[:-1]
        d1_ema5[1:] = np.where(both, np.clip((log_ema5[1:] - log_ema5[:-1]) / dt[1:, None], -30.0, 30.0), 0.0)

    seq26 = np.zeros((L, 7, B), dtype=np.float32)
    seq26[:, :5, :] = seq25
    seq26[:, 5, :] = (med_rel / 3.0).astype(np.float32)
    seq26[:, 6, :] = (d1_ema5 / 10.0).astype(np.float32)

    # Smoothed p_max & spike detector (purely causal)
    pmax_s = pd.Series(np.where(row_ok, np.maximum(p_max, eps), np.nan))
    pmax_med3 = pmax_s.rolling(3, min_periods=1).median().ffill().fillna(eps).to_numpy(dtype=np.float64)
    pmax_ema20 = pmax_s.ewm(span=20, min_periods=1, adjust=False).mean().ffill().fillna(eps).to_numpy(dtype=np.float64)
    pmax_ema5 = pmax_s.ewm(span=5, min_periods=1, adjust=False).mean().ffill().fillna(eps).to_numpy(dtype=np.float64)
    smooth_rel_atten = np.where(row_ok, np.clip(np.log(np.maximum(pmax_med3, eps) / np.maximum(pmax_ema20, eps)), -6.0, 2.0), 0.0)

    log_pmax = np.log(np.maximum(p_max, eps))
    log_pmax_ema5 = np.log(np.maximum(pmax_ema5, eps))
    smooth_ema_d1 = np.zeros(L, dtype=np.float64)
    raw_d1 = np.zeros(L, dtype=np.float64)
    if L > 1:
        both_row = row_ok[1:] & row_ok[:-1]
        smooth_ema_d1[1:] = np.where(both_row, np.clip((log_pmax_ema5[1:] - log_pmax_ema5[:-1]) / dt[1:], -30.0, 30.0), 0.0)
        raw_d1[1:] = np.where(both_row, np.clip(log_pmax[1:] - log_pmax[:-1], -6.0, 6.0), 0.0)
    abs_d1_s = pd.Series(np.abs(raw_d1))
    roll_med = abs_d1_s.rolling(20, min_periods=3).median().fillna(0.05).to_numpy(dtype=np.float64)
    outlier_flag = np.where(row_ok & (np.abs(raw_d1) > np.maximum(3.0 * roll_med, 0.15)), 1.0, 0.0)

    # Neighbor-beam Fresnel diffraction asymmetry around instantaneous strongest beam b*
    b_star = np.argmax(p_zero, axis=1)
    idx_ar = np.arange(L)
    left1 = p_zero[idx_ar, np.maximum(b_star - 1, 0)]
    right1 = p_zero[idx_ar, np.minimum(b_star + 1, B - 1)]
    nbr_left_ratio = np.where(row_ok, np.clip(left1 / np.maximum(p_max, eps), 0.0, 1.5), 0.0)
    nbr_right_ratio = np.where(row_ok, np.clip(right1 / np.maximum(p_max, eps), 0.0, 1.5), 0.0)

    left3 = np.array([p_zero[i, max(0, b_star[i] - 3):b_star[i]].sum() for i in range(L)], dtype=np.float64)
    right3 = np.array([p_zero[i, b_star[i] + 1:min(B, b_star[i] + 4)].sum() for i in range(L)], dtype=np.float64)
    ctr5 = np.array([p_zero[i, max(0, b_star[i] - 2):min(B, b_star[i] + 3)].sum() for i in range(L)], dtype=np.float64)
    nbr_asym = np.where(row_ok, np.clip((right3 - left3) / np.maximum(ctr5, eps), -2.0, 2.0), 0.0)

    total_p = np.maximum(p_zero.sum(axis=1), eps)
    nbr7_frac = np.array([p_zero[i, max(0, b_star[i] - 3):min(B, b_star[i] + 4)].sum() / total_p[i] for i in range(L)], dtype=np.float64)
    nbr_drift = np.zeros(L, dtype=np.float64)
    if L > 2:
        nbr_drift[2:] = np.where(row_ok[2:] & row_ok[:-2], nbr7_frac[2:] - nbr7_frac[:-2], 0.0)

    probs = p_zero / total_p[:, None]
    beams_grid = np.arange(B, dtype=np.float64)[None, :]
    mu_b = (probs * beams_grid).sum(axis=1, keepdims=True)
    beam_spread = np.where(row_ok, np.sqrt(((probs * (beams_grid - mu_b) ** 2).sum(axis=1))) / float(B), 0.0)

    out_df = eng25.copy()
    out_df["p64_smooth_rel_atten"] = smooth_rel_atten.astype(np.float32)
    out_df["p64_smooth_ema_d1"] = smooth_ema_d1.astype(np.float32)
    out_df["p64_outlier_spike_flag"] = outlier_flag.astype(np.float32)
    out_df["p64_nbr_left_ratio"] = nbr_left_ratio.astype(np.float32)
    out_df["p64_nbr_right_ratio"] = nbr_right_ratio.astype(np.float32)
    out_df["p64_nbr_asym"] = nbr_asym.astype(np.float32)
    out_df["p64_nbr_energy_drift"] = nbr_drift.astype(np.float32)
    out_df["p64_beam_ang_spread"] = beam_spread.astype(np.float32)
    return out_df, seq26


def compute_causal_lidar_temporal_features(
    bev: np.ndarray,
    lid_min_range: np.ndarray,
    dt_s: np.ndarray,
    lid_ok: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute 6 causal temporal-delta BEV & corridor occupancy features for 1 episode.

    `bev` is expected as `(L, 2, 32, 32)` with channels `[raw, scr]` normalized in `[0, 1]`.
    """
    b = np.asarray(bev, dtype=np.float32)
    L = len(b)
    dt = np.clip(np.asarray(dt_s, dtype=np.float32), 0.02, 0.5)
    ok = (np.asarray(lid_ok, dtype=np.float32) > 0.5) if lid_ok is not None else np.ones(L, dtype=bool)
    scr = b[:, 1]  # (L, 32, 32) background-subtracted occupancy

    delta_mean = np.zeros(L, dtype=np.float32)
    delta_max = np.zeros(L, dtype=np.float32)
    if L > 1:
        diff = np.abs(scr[1:] - scr[:-1])
        valid_pair = ok[1:] & ok[:-1]
        delta_mean[1:] = np.where(valid_pair, diff.mean(axis=(1, 2)), 0.0)
        delta_max[1:] = np.where(valid_pair, diff.max(axis=(1, 2)), 0.0)

    # Approximate central radial corridor zones (central ~10-16 px radius in 32x32 centered BEV)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 32), np.linspace(-1.0, 1.0, 32), indexing="ij")
    rad = np.hypot(xx, yy)
    mask_3m = rad <= 0.35
    mask_6m = rad <= 0.65
    occ3 = np.where(ok, scr[:, mask_3m].mean(axis=1), 0.0).astype(np.float32)
    occ6 = np.where(ok, scr[:, mask_6m].mean(axis=1), 0.0).astype(np.float32)
    occ_delta = np.zeros(L, dtype=np.float32)
    if L > 2:
        occ_delta[2:] = np.where(ok[2:] & ok[:-2], occ6[2:] - occ6[:-2], 0.0)

    mr = np.nan_to_num(np.asarray(lid_min_range, dtype=np.float32), nan=0.0)
    mr_rate = np.zeros(L, dtype=np.float32)
    if L > 1:
        mr_rate[1:] = np.where(ok[1:] & ok[:-1], np.clip((mr[1:] - mr[:-1]) / dt[1:], -20.0, 20.0), 0.0)

    return pd.DataFrame({
        "lid_p26_bev_delta_mean": delta_mean,
        "lid_p26_bev_delta_max": delta_max,
        "lid_p26_corridor_occ_3m": occ3,
        "lid_p26_corridor_occ_6m": occ6,
        "lid_p26_corridor_occ_delta": occ_delta,
        "lid_p26_min_range_rate_s": mr_rate,
    })


def pick_lidar2d_cache_episodes(episodes: list[pd.DataFrame], max_rows: int = 15000) -> list[pd.DataFrame]:
    """Match exact episode subset used when building `s{sid}_lidar2d.npz` caches."""
    pos_eps = [ep for ep in episodes if (ep["blocked"] == 1).any()]
    neg_eps = [ep for ep in episodes if not (ep["blocked"] == 1).any()]
    picked, tot = [], 0
    for ep in pos_eps + neg_eps:
        if len(ep) > max_rows and not picked:
            picked.append(ep.iloc[:max_rows].copy())
            break
        if tot + len(ep) <= max_rows:
            picked.append(ep)
            tot += len(ep)
    return picked


def load_lidar2d_cache_map(sid: int, l2d_cache_dir, proc_dir) -> tuple[dict[tuple[str, int], int], np.ndarray, list[pd.DataFrame]]:
    """Return `((episode_id, sample_index) -> bev_row_idx, bev_arr, picked_episodes)` with strict length assertion."""
    from pathlib import Path

    z = np.load(Path(l2d_cache_dir) / f"s{sid:02d}_lidar2d.npz")
    eps = pd.read_pickle(Path(proc_dir) / f"scenario{sid}_episodes.pkl")
    picked = pick_lidar2d_cache_episodes(eps, max_rows=15000)
    df_sub = pd.concat(picked, ignore_index=True)
    bev = z["bev"]
    assert len(df_sub) == len(bev), f"Lidar2D cache length mismatch for s{sid}: {len(df_sub)} vs {len(bev)}"
    row_map = {
        (str(eid), int(sidx)): idx
        for idx, (eid, sidx) in enumerate(zip(df_sub["episode_id"], df_sub["sample_index"]))
    }
    return row_map, bev, picked

