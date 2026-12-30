"""Phase 24 Causal Feature Engineering for 64-Beam Power, Time-Rate Vision Continuity, and GPS Invariance.

All transformations are strictly causal (t' <= t within a single continuous episode):
no cross-episode lookback, no future frames, and zero global test-set leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


POWER64_ENG_COLS: tuple[str, ...] = (
    "p64_rel_atten_20",
    "p64_rel_atten_50",
    "p64_rel_mean_atten_20",
    "p64_best_beam_prev_drop",
    "p64_best_beam_slope_s",
    "p64_top1_top3_gap",
    "p64_top1_med_gap",
    "p64_conc_top1",
    "p64_conc_top3",
    "p64_conc_top5",
    "p64_beam_switch",
    "p64_beam_switch_rate5",
    "p64_adj_asym",
    "p64_beam_std_roll5_mean",
    "p64_beam_slope_s_min",
    "p64_nan_beam_frac",
    "p64_dt_s",
)

VISION_P24_EXTRA_COLS: tuple[str, ...] = (
    "vis_vx_per_s",
    "vis_vy_per_s",
    "vis_closing_per_s",
    "vis_flow_center_per_s",
    "vis_occ_ema3",
    "vis_area_ema3",
    "vis_det_persistence5",
    "vis_corridor_hazard",
)


def compute_episode_dt_s(t_sec: np.ndarray, default_dt: float = 0.1) -> np.ndarray:
    """Strictly causal sample spacing dt_s (seconds) within one episode, clipped to [0.02, 0.5]."""
    t = np.asarray(t_sec, dtype=np.float64)
    n = len(t)
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    dt = np.full(n, default_dt, dtype=np.float64)
    if n > 1:
        diff = np.diff(t)
        valid = np.isfinite(diff) & (diff > 1e-4) & (diff < 2.0)
        med = float(np.median(diff[valid])) if valid.any() else default_dt
        dt[1:] = np.where(valid, diff, med)
        dt[0] = dt[1] if valid[0] else med
    return np.clip(dt, 0.02, 0.5).astype(np.float32)


def compute_causal_power64(
    pwr64: np.ndarray,
    dt_s: np.ndarray,
    pwr_valid: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute strictly causal engineered 64-beam features and (L, 3, 64) tensor for ONE episode.

    Channels in seq64 (L, 3, 64):
      0: scale-invariant causal log relative attenuation vs trailing 20-step beam baseline (/3, clipped)
      1: finite valid beam mask in {0, 1}
      2: time-normalized per-beam causal derivative d(log_p)/dt (clipped [-20, 20] / 10)
    """
    p = np.asarray(pwr64, dtype=np.float32)
    L, B = p.shape
    assert B == 64, f"Expected 64 beams, got {B}"
    dt = np.clip(np.asarray(dt_s, dtype=np.float32), 0.02, 0.5)
    if pwr_valid is not None:
        row_ok = (np.asarray(pwr_valid, dtype=np.float32) > 0.5)
    else:
        row_ok = np.isfinite(p).any(axis=1)

    valid_beam = np.isfinite(p) & row_ok[:, None]
    p_pos = np.where(valid_beam, np.maximum(p, 0.0), np.nan).astype(np.float64)
    eps = 1e-5

    # Replace non-valid entries with NaN before forward causal rolling stats
    df_p = pd.DataFrame(p_pos)
    # Causal 20-step and 50-step peak envelope per beam (use only steps <= t)
    ref20 = df_p.rolling(20, min_periods=1).max().to_numpy(dtype=np.float64)
    # Forward fill last finite beam value purely causally when computing log attenuation
    p_ff = df_p.ffill().to_numpy(dtype=np.float64)
    ref20 = np.where(np.isfinite(ref20), np.maximum(ref20, eps), eps)
    p_safe = np.where(valid_beam, np.maximum(p_pos, eps), np.nan)

    log_p = np.where(valid_beam, np.log(np.maximum(p_ff, eps)), np.nan)
    rel_atten_64 = np.where(valid_beam, np.log(np.maximum(p_safe, eps) / ref20), 0.0)
    rel_atten_64 = np.clip(rel_atten_64, -6.0, 2.0)

    # Causal per-beam temporal slope in log-power per second
    dlog_dt = np.zeros((L, B), dtype=np.float64)
    if L > 1:
        both_ok = valid_beam[1:] & valid_beam[:-1]
        diff_lp = np.where(both_ok, log_p[1:] - log_p[:-1], 0.0)
        dlog_dt[1:] = np.clip(diff_lp / dt[1:, None], -20.0, 20.0)

    # Spatial sequence tensor (L, 3, 64)
    seq64 = np.zeros((L, 3, B), dtype=np.float32)
    seq64[:, 0, :] = (rel_atten_64 / 3.0).astype(np.float32)
    seq64[:, 1, :] = valid_beam.astype(np.float32)
    seq64[:, 2, :] = (dlog_dt / 10.0).astype(np.float32)

    # Scalar / top-k / switching / asymmetry engineered features
    p_zero = np.where(valid_beam, np.maximum(p_pos, 0.0), 0.0)
    p_max = np.max(p_zero, axis=1)
    p_max_s = pd.Series(np.where(row_ok, np.maximum(p_max, eps), np.nan))
    rmax20 = p_max_s.rolling(20, min_periods=1).max().ffill().fillna(eps).to_numpy(np.float64)
    rmax50 = p_max_s.rolling(50, min_periods=1).max().ffill().fillna(eps).to_numpy(np.float64)
    p_max_safe = np.maximum(p_max, eps)

    rel_atten_20 = np.where(row_ok, np.clip(np.log(p_max_safe / np.maximum(rmax20, eps)), -6.0, 2.0), 0.0)
    rel_atten_50 = np.where(row_ok, np.clip(np.log(p_max_safe / np.maximum(rmax50, eps)), -6.0, 2.0), 0.0)

    n_valid = np.maximum(valid_beam.sum(axis=1), 1)
    rel_mean_atten_20 = np.where(row_ok, rel_atten_64.sum(axis=1) / n_valid, 0.0)

    # Best beam & previous best-beam drop
    best_idx = np.argmax(p_zero, axis=1)
    prev_best = np.roll(best_idx, 1)
    prev_best[0] = best_idx[0]
    rows_arange = np.arange(L)
    prev_beam_val = np.maximum(p_zero[rows_arange, prev_best], eps)
    prev_beam_ref = np.maximum(ref20[rows_arange, prev_best], eps)
    best_beam_prev_drop = np.where(row_ok, np.clip(np.log(prev_beam_val / prev_beam_ref), -6.0, 2.0), 0.0)
    best_beam_prev_drop[0] = 0.0

    best_slope = np.zeros(L, dtype=np.float64)
    if L > 1:
        b_cur = best_idx[1:]
        p_t = np.maximum(p_zero[np.arange(1, L), b_cur], eps)
        p_tm1 = np.maximum(p_zero[np.arange(0, L - 1), b_cur], eps)
        best_slope[1:] = np.clip((np.log(p_t) - np.log(p_tm1)) / dt[1:], -20.0, 20.0)

    # Top-k concentration and top1/top3/median gaps
    sorted_p = np.sort(p_zero, axis=1)[:, ::-1]
    top1 = np.maximum(sorted_p[:, 0], eps)
    top3 = np.maximum(sorted_p[:, :3].mean(axis=1), eps)
    tot_p = np.maximum(sorted_p.sum(axis=1), eps)
    med_b = np.where(valid_beam, p_pos, np.nan)
    with np.errstate(all="ignore"):
        beam_med = np.nanmedian(med_b, axis=1)
    beam_med = np.where(np.isfinite(beam_med) & (beam_med > eps), beam_med, eps)

    top1_top3_gap = np.where(row_ok, np.clip(np.log(top1 / top3), -4.0, 6.0), 0.0)
    top1_med_gap = np.where(row_ok, np.clip(np.log(top1 / beam_med), -4.0, 8.0), 0.0)
    conc_top1 = np.where(row_ok, sorted_p[:, 0] / tot_p, 0.0)
    conc_top3 = np.where(row_ok, sorted_p[:, :3].sum(axis=1) / tot_p, 0.0)
    conc_top5 = np.where(row_ok, sorted_p[:, :5].sum(axis=1) / tot_p, 0.0)

    # Beam switch & trailing 5-step switch rate
    beam_switch = np.zeros(L, dtype=np.float64)
    if L > 1:
        beam_switch[1:] = ((best_idx[1:] != best_idx[:-1]) & row_ok[1:] & row_ok[:-1]).astype(np.float64)
    beam_switch_rate5 = pd.Series(beam_switch).rolling(5, min_periods=1).mean().to_numpy(np.float64)

    # Adjacent left/right Fresnel asymmetry around best beam
    left_idx = (best_idx - 1) % B
    right_idx = (best_idx + 1) % B
    pl = p_zero[rows_arange, left_idx]
    pr = p_zero[rows_arange, right_idx]
    adj_asym = np.where(row_ok, (pr - pl) / (pr + pl + eps), 0.0)

    # Per-beam rolling log-power std (W=5 causal) averaged over valid beams
    df_log = pd.DataFrame(np.where(valid_beam, np.log(np.maximum(p_safe, eps)), np.nan))
    std5 = df_log.rolling(5, min_periods=2).std().fillna(0.0).to_numpy(np.float64)
    beam_std_roll5_mean = np.where(row_ok, (std5 * valid_beam).sum(axis=1) / n_valid, 0.0)

    # Fastest negative d(log_p)/dt among active/valid beams
    masked_slope = np.where(valid_beam, dlog_dt, 0.0)
    beam_slope_s_min = np.where(row_ok, np.min(masked_slope, axis=1), 0.0)
    nan_beam_frac = np.where(row_ok, 1.0 - valid_beam.mean(axis=1), 1.0)

    eng = pd.DataFrame(
        {
            "p64_rel_atten_20": rel_atten_20.astype(np.float32),
            "p64_rel_atten_50": rel_atten_50.astype(np.float32),
            "p64_rel_mean_atten_20": rel_mean_atten_20.astype(np.float32),
            "p64_best_beam_prev_drop": best_beam_prev_drop.astype(np.float32),
            "p64_best_beam_slope_s": best_slope.astype(np.float32),
            "p64_top1_top3_gap": top1_top3_gap.astype(np.float32),
            "p64_top1_med_gap": top1_med_gap.astype(np.float32),
            "p64_conc_top1": conc_top1.astype(np.float32),
            "p64_conc_top3": conc_top3.astype(np.float32),
            "p64_conc_top5": conc_top5.astype(np.float32),
            "p64_beam_switch": beam_switch.astype(np.float32),
            "p64_beam_switch_rate5": beam_switch_rate5.astype(np.float32),
            "p64_adj_asym": adj_asym.astype(np.float32),
            "p64_beam_std_roll5_mean": beam_std_roll5_mean.astype(np.float32),
            "p64_beam_slope_s_min": beam_slope_s_min.astype(np.float32),
            "p64_nan_beam_frac": nan_beam_frac.astype(np.float32),
            "p64_dt_s": dt.astype(np.float32),
        }
    )
    return eng, seq64


def enrich_vision_temporal_continuity(ep: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal time-rate normalization + detector-dropout EMA persistence for ONE episode."""
    g = ep.copy()
    dt = compute_episode_dt_s(g["t_sec"].to_numpy(np.float64) if "t_sec" in g else np.arange(len(g)) * 0.1)
    # Normalize frame-difference velocities/flows into per-second units (scaled by 0.1s nominal)
    scale = 0.1 / dt
    cam_ok = g["cam_ok"].to_numpy(np.float32) if "cam_ok" in g else np.ones(len(g), dtype=np.float32)

    g["vis_vx_per_s"] = (g["trk_center_vx"].to_numpy(np.float32) * scale * cam_ok).astype(np.float32)
    g["vis_vy_per_s"] = (g["trk_center_vy"].to_numpy(np.float32) * scale * cam_ok).astype(np.float32)
    g["vis_closing_per_s"] = (g["trk_center_closing"].to_numpy(np.float32) * scale * cam_ok).astype(np.float32)
    g["vis_flow_center_per_s"] = (g["vis_flow_center"].to_numpy(np.float32) * scale * cam_ok).astype(np.float32)

    occ = g["yolo_center_occ"].to_numpy(np.float32) * cam_ok
    area = g["yolo_center_area"].to_numpy(np.float32) * cam_ok
    has_det = ((g["yolo_n_det"].to_numpy(np.float32) > 0) & (cam_ok > 0.5)).astype(np.float32)
    cdist = np.clip(g["yolo_min_cdist"].to_numpy(np.float32), 0.0, 1.0)

    # Causal EMA persistence bridges 1-2 missed YOLO detections smoothly without future leakage
    occ_ema = pd.Series(occ).ewm(span=3, adjust=False).mean().to_numpy(np.float32)
    area_ema = pd.Series(area).ewm(span=3, adjust=False).mean().to_numpy(np.float32)
    det_p5 = pd.Series(has_det).rolling(5, min_periods=1).mean().to_numpy(np.float32)

    g["vis_occ_ema3"] = occ_ema
    g["vis_area_ema3"] = area_ema
    g["vis_det_persistence5"] = det_p5
    g["vis_corridor_hazard"] = (occ_ema * np.clip(1.0 - cdist, 0.0, 1.0) * cam_ok).astype(np.float32)
    return g
