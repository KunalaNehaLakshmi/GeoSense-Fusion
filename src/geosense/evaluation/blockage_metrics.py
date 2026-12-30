"""Phase 0.1 Standardized Blockage Evaluation Harness.

Provides leak-free metrics, false-alarm-budget recall, lead-time-bucket recall,
event-level handoff simulation summaries, within-episode contiguous block
bootstrap confidence intervals, and paired-difference significance tests.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ..decision.handoff import HandoffConfig, blockage_events, simulate_handoff

HORIZON_NAMES = ("y_0.5", "y_1", "y_2")


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Uniform-bin Expected Calibration Error matching geosense.models.trainer.ece."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    err = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        mask = (p >= a) & (p < b if b < 1.0 else p <= b)
        if mask.any():
            err += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(err)


def tune_threshold_val(
    y_val: np.ndarray,
    p_val: np.ndarray,
    grid: np.ndarray | None = None,
) -> float:
    """Select classification threshold maximizing binary F1 strictly on validation labels."""
    y = np.asarray(y_val)
    p = np.asarray(p_val, dtype=np.float64)
    valid = ~np.isnan(y)
    yy = y[valid].astype(int)
    pp = p[valid]
    if len(yy) == 0 or len(np.unique(yy)) < 2:
        return 0.5
    if grid is None:
        grid = np.linspace(0.10, 0.85, 16)
    best_f1, best_t = -1.0, 0.5
    for thr in grid:
        _, _, f1, _ = precision_recall_fscore_support(
            yy, (pp >= float(thr)).astype(int), average="binary", zero_division=0
        )
        if float(f1) > best_f1:
            best_f1, best_t = float(f1), float(thr)
    return float(best_t)


def classification_summary(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict:
    """Compute PR-AUC, ROC-AUC, thresholded metrics, calibration, and confusion matrix."""
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=np.float64)
    valid = ~np.isnan(y)
    yy = y[valid].astype(int)
    pp = np.clip(p[valid], 1e-7, 1.0 - 1e-7)
    n = int(len(yy))
    pos = int(yy.sum()) if n > 0 else 0
    base_rate = float(yy.mean()) if n > 0 else 0.0
    if n == 0 or len(np.unique(yy)) < 2:
        return {
            "n": n, "pos": pos, "base_rate": round(base_rate, 6),
            "threshold": float(threshold), "pr_auc": None, "roc_auc": None,
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0,
            "always_no_accuracy": round(1.0 - base_rate, 4),
            "ece": 0.0, "brier": 0.0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        }
    pred = (pp >= float(threshold)).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yy, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
    return {
        "n": n,
        "pos": pos,
        "base_rate": round(base_rate, 6),
        "threshold": float(threshold),
        "pr_auc": round(float(average_precision_score(yy, pp)), 4),
        "roc_auc": round(float(roc_auc_score(yy, pp)), 4),
        "precision": round(float(pr), 4),
        "recall": round(float(rc), 4),
        "f1": round(float(f1), 4),
        "accuracy": round(float(accuracy_score(yy, pred)), 4),
        "always_no_accuracy": round(1.0 - base_rate, 4),
        "ece": round(float(expected_calibration_error(yy, pp, n_bins=n_bins)), 4),
        "brier": round(float(brier_score_loss(yy, pp)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def event_level_handoff_summary(
    episodes: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    cfg: HandoffConfig | None = None,
) -> dict:
    """Aggregate simulate_handoff over (t_sec, risk, blocked) episodes."""
    cfg = cfg or HandoffConfig()
    if not episodes:
        return {
            "n_events": 0, "n_success": 0, "n_late": 0, "n_missed": 0, "n_censored": 0,
            "false_alarms": 0, "duration_min": 0.0, "fa_per_min": 0.0,
            "success_rate": 0.0, "detection_rate": 0.0, "outage_reduction_pct": 0.0,
        }
    sims = [simulate_handoff(t_s, r_s, b_s, cfg) for t_s, r_s, b_s in episodes]
    dur_min = sum(float(t_s[-1] - t_s[0]) for t_s, _, _ in episodes if len(t_s) >= 2) / 60.0
    keys = ("n_events", "n_success", "n_late", "n_missed", "n_censored", "n_triggers", "false_alarms", "reactive_outage_s", "proactive_outage_s")
    agg = {k: sum(s[k] for s in sims) for k in keys}
    n_ev = max(int(agg["n_events"]), 1)
    reac = max(float(agg["reactive_outage_s"]), 1e-9)
    return {
        "n_events": int(agg["n_events"]),
        "n_success": int(agg["n_success"]),
        "n_late": int(agg["n_late"]),
        "n_missed": int(agg["n_missed"]),
        "n_censored": int(agg["n_censored"]),
        "false_alarms": int(agg["false_alarms"]),
        "duration_min": round(float(dur_min), 3),
        "fa_per_min": round(float(agg["false_alarms"]) / max(dur_min, 1e-9), 3),
        "success_rate": round(float(agg["n_success"]) / n_ev, 4),
        "detection_rate": round(float(agg["n_success"] + agg["n_late"]) / n_ev, 4),
        "outage_reduction_pct": round(100.0 * (agg["reactive_outage_s"] - agg["proactive_outage_s"]) / reac, 2),
    }


def recall_at_fa_per_min(
    y_true: np.ndarray,
    probs: np.ndarray,
    episodes: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    targets_fa_per_min: Iterable[float] = (2.0, 6.0),
    cfg: HandoffConfig | None = None,
    thr_grid: np.ndarray | None = None,
) -> dict:
    """Measure frame recall and event-level recall under false-alarm-per-minute caps.

    `episodes` contains `(t_sec, risk_series, blocked_bool)` per contiguous episode
    aligned with the probabilities (typically `risk_series` is filled on predicted rows
    and 0 elsewhere). For each threshold in `thr_grid`, handoff simulation counts
    false alarms per minute; the lowest threshold with `fa_per_min <= target` is chosen.
    """
    cfg = cfg or HandoffConfig()
    if thr_grid is None:
        thr_grid = np.round(np.linspace(0.01, 0.99, 99), 4)
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=np.float64)
    valid = ~np.isnan(y)
    yy = y[valid].astype(int)
    pp = p[valid]
    pos_mask = yy == 1

    sweep = []
    for thr in thr_grid:
        thr_f = float(thr)
        ho_cfg = HandoffConfig(
            switch_delay_s=cfg.switch_delay_s,
            reactive_detect_delay_s=cfg.reactive_detect_delay_s,
            false_alarm_interruption_s=cfg.false_alarm_interruption_s,
            cooldown_s=cfg.cooldown_s,
            validity_window_s=cfg.validity_window_s,
            risk_threshold=thr_f,
        )
        ho = event_level_handoff_summary(episodes, ho_cfg)
        frame_rec = float((pp[pos_mask] >= thr_f).mean()) if pos_mask.any() else 0.0
        sweep.append({
            "threshold": thr_f,
            "fa_per_min": ho["fa_per_min"],
            "frame_recall": round(frame_rec, 4),
            "event_recall": ho["detection_rate"],
            "handoff_success_rate": ho["success_rate"],
            "outage_reduction_pct": ho["outage_reduction_pct"],
        })

    out = {}
    for target in targets_fa_per_min:
        key = f"fa_le_{target:g}_per_min"
        feasible = [row for row in sweep if row["fa_per_min"] <= float(target)]
        if not feasible:
            out[key] = {
                "target_fa_per_min": float(target),
                "attainable": False,
                "threshold": 1.0,
                "fa_per_min": sweep[-1]["fa_per_min"] if sweep else 0.0,
                "frame_recall": 0.0,
                "event_recall": 0.0,
                "handoff_success_rate": 0.0,
                "outage_reduction_pct": 0.0,
            }
        else:
            best = max(feasible, key=lambda r: (r["frame_recall"], r["event_recall"], -r["threshold"]))
            out[key] = {"target_fa_per_min": float(target), "attainable": True, **best}
    return out


def recall_by_lead_time(
    episodes_pred: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    threshold: float = 0.5,
    buckets: Sequence[tuple[float, float]] = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0)),
) -> dict:
    """Compute frame recall and event recall binned by true lead time to next blockage onset.

    Each element of `episodes_pred` is `(t_sec, blocked_bool, probs_1d, eval_mask)`
    for one contiguous episode, where `eval_mask` marks rows that have a valid
    prediction (`True` on predicted rows, `False` on truncated warmup rows).
    For every frame with `blocked == 0` strictly before the next blockage onset
    `t_onset`, `lead = t_onset - t_sec[i]`.
    """
    bucket_hits: dict[str, list[bool]] = {}
    event_hits: dict[str, list[bool]] = {}
    labels = []
    for lo, hi in buckets:
        lbl = f"<{hi:g}s" if lo == 0.0 else f"{lo:g}-{hi:g}s"
        labels.append((lo, hi, lbl))
        bucket_hits[lbl] = []
        event_hits[lbl] = []

    for t_sec, blocked, probs, eval_mask in episodes_pred:
        t = np.asarray(t_sec, dtype=np.float64)
        blk = np.asarray(blocked, dtype=bool)
        pr = np.asarray(probs, dtype=np.float64)
        em = np.asarray(eval_mask, dtype=bool)
        events = blockage_events(t, blk)
        if not events:
            continue
        for ev_idx, (st, _en) in enumerate(events):
            if st == 0:
                continue  # censored ongoing blockage at episode start
            t_onset = float(t[st])
            prev_end = events[ev_idx - 1][1] if ev_idx > 0 else -1
            # Pre-onset non-blocked evaluated frames between previous event and this onset
            idx = np.arange(prev_end + 1, st)
            idx = idx[em[idx] & (~blk[idx])]
            if len(idx) == 0:
                continue
            leads = t_onset - t[idx]
            fired = pr[idx] >= float(threshold)
            for lo, hi, lbl in labels:
                if lo == 0.0:
                    bm = (leads > 0.0) & (leads <= hi + 1e-9)
                else:
                    bm = (leads > lo + 1e-9) & (leads <= hi + 1e-9)
                if bm.any():
                    bucket_hits[lbl].extend(fired[bm].tolist())
                    event_hits[lbl].append(bool(fired[bm].any()))

    res = {}
    for _, _, lbl in labels:
        fh = bucket_hits[lbl]
        eh = event_hits[lbl]
        res[lbl] = {
            "n_frames": len(fh),
            "frame_recall": round(float(np.mean(fh)), 4) if fh else None,
            "n_events_covered": len(eh),
            "event_recall": round(float(np.mean(eh)), 4) if eh else None,
        }
    return res


def build_within_episode_blocks(
    n: int,
    episode_ids: np.ndarray | Sequence | None = None,
    n_blocks: int = 20,
    block_size: int | None = None,
) -> list[np.ndarray]:
    """Partition indices [0, n) into contiguous blocks that never cross episode boundaries."""
    if n <= 0:
        return []
    if episode_ids is None:
        ep = np.zeros(n, dtype=np.int64)
    else:
        ep = np.asarray(episode_ids)
        if len(ep) != n:
            raise ValueError(f"episode_ids length {len(ep)} != n {n}")

    # Preserve contiguous runs of identical episode IDs
    splits = [0] + (np.flatnonzero(ep[1:] != ep[:-1]) + 1).tolist() + [n]
    runs = [np.arange(a, b, dtype=np.int64) for a, b in zip(splits[:-1], splits[1:]) if b > a]

    blocks: list[np.ndarray] = []
    if block_size is not None and block_size > 0:
        for run in runs:
            for s in range(0, len(run), block_size):
                blocks.append(run[s : s + block_size])
        return blocks

    total_len = sum(len(r) for r in runs)
    alloc = [max(1, int(round(n_blocks * len(r) / max(total_len, 1)))) for r in runs]
    for run, k in zip(runs, alloc):
        k_eff = min(k, len(run))
        for blk in np.array_split(run, k_eff):
            if len(blk) > 0:
                blocks.append(blk)
    return blocks


def block_bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    episode_ids: np.ndarray | Sequence | None = None,
    n_blocks: int = 20,
    block_size: int | None = None,
    n_boot: int = 400,
    seed: int = 42,
) -> dict:
    """Contiguous within-episode block bootstrap 95% confidence interval."""
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=np.float64)
    valid = ~np.isnan(y)
    yy = y[valid].astype(int)
    pp = p[valid]
    ep = np.asarray(episode_ids)[valid] if episode_ids is not None else None

    if metric_fn is None:
        metric_fn = lambda yt, pr: float(average_precision_score(yt, pr))

    point = float(metric_fn(yy, pp)) if len(np.unique(yy)) >= 2 else float("nan")
    blocks = build_within_episode_blocks(len(yy), ep, n_blocks=n_blocks, block_size=block_size)
    if not blocks:
        return {"point": None, "mean": None, "std": None, "ci95": [None, None], "n_blocks": 0, "n_boot": 0}

    rng = np.random.default_rng(seed)
    vals = []
    nb = len(blocks)
    for _ in range(n_boot):
        pick = rng.integers(0, nb, size=nb)
        idx = np.concatenate([blocks[j] for j in pick])
        if len(np.unique(yy[idx])) < 2:
            continue
        vals.append(float(metric_fn(yy[idx], pp[idx])))

    if not vals:
        return {"point": round(point, 4) if np.isfinite(point) else None, "mean": None, "std": None, "ci95": [None, None], "n_blocks": nb, "n_boot": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "point": round(point, 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
        "n_blocks": nb,
        "n_boot": len(vals),
    }


def paired_block_bootstrap_diff(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    episode_ids: np.ndarray | Sequence | None = None,
    n_blocks: int = 20,
    block_size: int | None = None,
    n_boot: int = 400,
    seed: int = 42,
) -> dict:
    """Paired block-bootstrap 95% CI for metric(A) - metric(B) on identical within-episode blocks."""
    y = np.asarray(y_true)
    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    valid = ~np.isnan(y)
    yy = y[valid].astype(int)
    aa, bb = pa[valid], pb[valid]
    ep = np.asarray(episode_ids)[valid] if episode_ids is not None else None

    if metric_fn is None:
        metric_fn = lambda yt, pr: float(average_precision_score(yt, pr))

    point_diff = float(metric_fn(yy, aa) - metric_fn(yy, bb)) if len(np.unique(yy)) >= 2 else 0.0
    blocks = build_within_episode_blocks(len(yy), ep, n_blocks=n_blocks, block_size=block_size)
    rng = np.random.default_rng(seed)
    diffs = []
    nb = len(blocks)
    for _ in range(n_boot):
        pick = rng.integers(0, nb, size=nb)
        idx = np.concatenate([blocks[j] for j in pick])
        if len(np.unique(yy[idx])) < 2:
            continue
        diffs.append(float(metric_fn(yy[idx], aa[idx]) - metric_fn(yy[idx], bb[idx])))

    arr = np.asarray(diffs, dtype=np.float64) if diffs else np.array([point_diff])
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    return {
        "point_diff": round(point_diff, 4),
        "diff_mean": round(float(arr.mean()), 4),
        "diff_std": round(float(arr.std()), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
        "n_blocks": nb,
        "n_boot": len(arr),
    }
