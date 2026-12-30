"""Unit tests with analytical ground-truth arrays for blockage_metrics.py (Phase 0.1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from geosense.evaluation.blockage_metrics import (
    block_bootstrap_ci,
    build_within_episode_blocks,
    classification_summary,
    expected_calibration_error,
    paired_block_bootstrap_diff,
    recall_at_fa_per_min,
    recall_by_lead_time,
    tune_threshold_val,
)


def test_classification_summary_and_ece_exact():
    y = np.array([0, 0, 1, 1, np.nan])
    p = np.array([0.1, 0.2, 0.8, 0.9, 0.5])
    res = classification_summary(y, p, threshold=0.5)
    assert res["n"] == 4 and res["pos"] == 2
    assert res["pr_auc"] == 1.0 and res["roc_auc"] == 1.0
    assert res["f1"] == 1.0 and res["precision"] == 1.0 and res["recall"] == 1.0
    assert res["always_no_accuracy"] == 0.5
    # ECE: bins [0.1,0.2] vs y=0 => mean p=0.15, err=0.15; [0.8,0.9] vs y=1 => mean p=0.85, err=0.15 => 0.15
    assert abs(expected_calibration_error(y[:4], p[:4]) - 0.15) < 1e-9
    assert tune_threshold_val(y, p) >= 0.25


def test_within_episode_blocks_never_cross_episodes():
    ep = np.array([10] * 17 + [20] * 13 + [30] * 10)
    blocks = build_within_episode_blocks(len(ep), episode_ids=ep, n_blocks=8)
    covered = np.concatenate(blocks)
    assert np.array_equal(np.sort(covered), np.arange(len(ep)))
    for b in blocks:
        assert len(np.unique(ep[b])) == 1


def test_paired_bootstrap_detects_clear_improvement_and_identical_null():
    rng = np.random.default_rng(7)
    ep = np.repeat(np.arange(10), 40)
    y = np.zeros(400, dtype=int)
    for e in range(10):
        y[e * 40 + 25 : e * 40 + 30] = 1
    p_good = np.where(y == 1, 0.85, 0.10) + rng.normal(0.0, 0.05, size=400)
    p_good = np.clip(p_good, 0.01, 0.99)
    p_bad = np.full(400, 0.20) + rng.normal(0.0, 0.05, size=400)
    p_bad = np.clip(p_bad, 0.01, 0.99)

    ci_good = block_bootstrap_ci(y, p_good, episode_ids=ep, n_blocks=20, n_boot=100, seed=1)
    assert ci_good["point"] > 0.95 and ci_good["ci95"][0] > 0.85

    diff_pos = paired_block_bootstrap_diff(y, p_good, p_bad, episode_ids=ep, n_blocks=20, n_boot=100, seed=1)
    assert diff_pos["excludes_zero"] is True and diff_pos["ci95"][0] > 0.5

    diff_null = paired_block_bootstrap_diff(y, p_good, p_good, episode_ids=ep, n_blocks=20, n_boot=50, seed=1)
    assert diff_null["excludes_zero"] is False and diff_null["point_diff"] == 0.0


def test_recall_at_fa_per_min_and_lead_time_buckets():
    # Two 60s episodes sampled at 10 Hz (600 steps each -> 2.0 min total)
    # Single blockage onset at t=40.0s (idx 400..410) in ep 0
    t = np.arange(600) * 0.1
    blk0 = np.zeros(600, dtype=bool)
    blk0[400:415] = True
    blk1 = np.zeros(600, dtype=bool)

    pr0 = np.full(600, 0.05)
    pr0[396:400] = 0.85  # lead in (0, 0.4s] -> <0.5s bucket
    pr0[391:395] = 0.65  # lead in (0.5, 0.9s] -> 0.5-1s bucket
    # nothing fired in 1-2s bucket
    pr1 = np.full(600, 0.05)
    # Plant 2 false alarm spikes at thr >= 0.70 (1.0 FA/min total across 2 min)
    pr1[50] = 0.75
    pr1[200] = 0.75

    em = np.ones(600, dtype=bool)
    lt = recall_by_lead_time([(t, blk0, pr0, em), (t, blk1, pr1, em)], threshold=0.5)
    assert lt["<0.5s"]["frame_recall"] == 0.8  # 4/5 frames (395..399 -> 0.5,0.4,0.3,0.2,0.1s; 395 is <=0.5s!)
    assert lt["0.5-1s"]["frame_recall"] == 0.8  # 390..394 -> 4/5 frames fired
    assert lt["1-2s"]["frame_recall"] == 0.0

    # Handoff FA cap check
    y_true = np.r_[((t >= 39.0) & (t < 40.0)).astype(float), np.zeros(600)]
    y_true[400:415] = np.nan
    probs = np.r_[pr0, pr1]
    fa = recall_at_fa_per_min(
        y_true, probs,
        episodes=[(t, pr0, blk0), (t, pr1, blk1)],
        targets_fa_per_min=(2.0, 6.0),
    )
    assert fa["fa_le_2_per_min"]["attainable"] is True
    assert fa["fa_le_2_per_min"]["frame_recall"] > 0.0
    assert fa["fa_le_6_per_min"]["attainable"] is True
