"""Regression & analytical unit tests for Phase 2 LOS geometry & causality (Phase 15)."""
from __future__ import annotations

import numpy as np

from geosense.data.los_geometry import (
    LOS_FRAME_COLS,
    OBJ_FEAT_COLS,
    LinkCorridor,
    build_track_aligned_windows,
    extract_episode_los_tracks,
    point_to_segment_distance,
    signed_corridor_box_distance,
)


def test_point_to_segment_and_corridor_box_exact():
    d, side = point_to_segment_distance(0.7, 0.5, 0.5, 0.3, 0.5, 0.7)
    assert abs(d - 0.2) < 1e-6 and side != 0.0
    corr = LinkCorridor((0.5, 0.3), (0.5, 0.7), x_min=0.4, x_max=0.6, y_min=0.3, y_max=0.7)
    assert signed_corridor_box_distance(0.5, 0.5, corr) < 0.0  # strictly inside
    assert abs(signed_corridor_box_distance(0.8, 0.5, corr) - 0.2) < 1e-6


def test_causal_los_tracks_approaching_tti_empty_frames_and_no_future_leakage():
    corr = LinkCorridor((0.5, 0.3), (0.5, 0.7), x_min=0.4, x_max=0.6, y_min=0.3, y_max=0.7)
    n = 12
    t_sec = np.arange(n) * 0.1
    dets = np.zeros((n, 4, 6), dtype=np.float32)
    # Vehicle enters at x=0.10 moving right at +0.20/s (steps 0..9), frame 10 empty, frame 11 reappears
    for i in range(10):
        cx = 0.10 + 0.02 * i
        dets[i, 0] = [cx - 0.05, 0.45, cx + 0.05, 0.60, 0.90, 2.0]

    obj_a, frame_a, tids_a, diag = extract_episode_los_tracks(dets, t_sec, corr, tracker_kind="deepsort", min_hits=1)
    assert obj_a.shape == (n, 8, len(OBJ_FEAT_COLS)) and tids_a.shape == (n, 8)
    assert frame_a.shape == (n, len(LOS_FRAME_COLS))
    # Frame 0: vel_valid == 0 (track birth -> no future lookahead)
    assert obj_a[0, 0, OBJ_FEAT_COLS.index("vel_valid")] == 0.0
    # Frame 3: confirmed moving right toward link x=0.5 -> v_toward > 0, tti_valid == 1, inv_tti > 0
    assert obj_a[3, 0, OBJ_FEAT_COLS.index("vel_valid")] == 1.0
    assert obj_a[3, 0, OBJ_FEAT_COLS.index("v_toward_link")] > 0.10
    assert obj_a[3, 0, OBJ_FEAT_COLS.index("tti_valid")] == 1.0
    assert obj_a[3, 0, OBJ_FEAT_COLS.index("inv_tti")] > 0.0
    # Frame 10 empty -> present == 0, default min_dist == 1.0
    assert obj_a[10, 0, 0] == 0.0
    assert frame_a[10, LOS_FRAME_COLS.index("los_min_dist")] == 1.0

    # Strict causality test: corrupt all detections for i >= 5 -> frames 0..4 must remain identical
    dets_pert = dets.copy()
    dets_pert[5:, 0, 0:4] = [0.85, 0.45, 0.95, 0.60]
    dets_pert[5:, 1] = [0.45, 0.45, 0.55, 0.60, 0.95, 0.0]
    obj_b, frame_b, _, _ = extract_episode_los_tracks(dets_pert, t_sec, corr, tracker_kind="deepsort", min_hits=1)
    np.testing.assert_allclose(obj_a[:5], obj_b[:5], atol=1e-6)
    np.testing.assert_allclose(frame_a[:5], frame_b[:5], atol=1e-6)

    # Track-ID alignment invariance test: even if slot order flips, aligned window follows same track_id
    wins = build_track_aligned_windows(obj_a, tids_a, np.array([5, 10]), win_len=4, max_tracks=8)
    assert wins.shape == (2, 4, 8, len(OBJ_FEAT_COLS))
    assert wins[0, :, 0, 0].sum() == 4.0 and wins[1, :, 0, 0].sum() == 0.0
