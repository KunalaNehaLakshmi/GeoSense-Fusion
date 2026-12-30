"""Phase 26 regression tests covering metric harness, causal Power-64/LiDAR features, and report hygiene."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from geosense.checkpointing import atomic_write_json
from geosense.data.los_geometry import (
    LOS_FRAME_COLS,
    OBJ_FEAT_COLS,
    extract_episode_los_tracks,
    link_x_at_y,
    load_link_corridors,
)
from geosense.data.phase26_power_lidar import (
    LIDAR_TEMP_EXTRA_COLS,
    POWER64_P26_COLS,
    compute_causal_lidar_temporal_features,
    compute_causal_power64_p26,
)
from geosense.decision.handoff import HandoffConfig
from geosense.evaluation.blockage_metrics import event_level_handoff_summary, tune_threshold_val
from geosense.models.trajectory_models import GeomAwareTrajectoryTCN


def test_power64_p26_strictly_causal_and_missing_safe() -> None:
    rng = np.random.default_rng(7)
    L = 40
    p_a = rng.uniform(0.05, 1.0, size=(L, 64)).astype(np.float32)
    p_b = p_a.copy()
    # Perturb strictly future rows t >= 25
    p_b[25:, :] = rng.uniform(5.0, 20.0, size=(L - 25, 64)).astype(np.float32)

    dt = np.full(L, 0.111, dtype=np.float32)
    pv = np.ones(L, dtype=np.float32)
    pv[5:8] = 0.0  # simulate missing sensor rows

    df_a, seq_a = compute_causal_power64_p26(p_a, dt, pv)
    df_b, seq_b = compute_causal_power64_p26(p_b, dt, pv)

    assert tuple(df_a.columns) == POWER64_P26_COLS
    assert seq_a.shape == (L, 7, 64)
    # Prefix t < 25 must be bitwise/float identical regardless of future spikes
    np.testing.assert_allclose(df_a.iloc[:25].to_numpy(), df_b.iloc[:25].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(seq_a[:25], seq_b[:25], atol=1e-6)
    # No NaN/Inf anywhere even with invalid rows
    assert np.isfinite(df_a.to_numpy()).all()
    assert np.isfinite(seq_a).all()


def test_lidar_temporal_features_strictly_causal() -> None:
    rng = np.random.default_rng(11)
    L = 30
    bev_a = rng.uniform(0.0, 1.0, size=(L, 2, 32, 32)).astype(np.float32)
    bev_b = bev_a.copy()
    bev_b[18:] = 1.0
    mr_a = rng.uniform(1.0, 10.0, size=L).astype(np.float32)
    mr_b = mr_a.copy()
    mr_b[18:] = 0.2
    dt = np.full(L, 0.10, dtype=np.float32)
    lok = np.ones(L, dtype=np.float32)
    lok[2] = 0.0

    df_a = compute_causal_lidar_temporal_features(bev_a, mr_a, dt, lok)
    df_b = compute_causal_lidar_temporal_features(bev_b, mr_b, dt, lok)

    assert tuple(df_a.columns) == LIDAR_TEMP_EXTRA_COLS
    np.testing.assert_allclose(df_a.iloc[:18].to_numpy(), df_b.iloc[:18].to_numpy(), atol=1e-6)
    assert np.isfinite(df_a.to_numpy()).all()


def test_masked_slots_and_zero_detections_invariant() -> None:
    torch.manual_seed(0)
    corridors = load_link_corridors("configs/link_annotations.yaml")
    assert set(corridors.keys()) == {16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29}
    # Link x within [0, 1]
    for c in corridors.values():
        lx = link_x_at_y(0.5, c)
        assert 0.0 <= lx <= 1.0

    # Tracker handles alternating all-zero detections cleanly without NaN
    dets = np.zeros((15, 12, 6), dtype=np.float32)
    dets[0, 0] = [0.2, 0.3, 0.3, 0.5, 0.8, 2.0]
    dets[2, 0] = [0.25, 0.31, 0.35, 0.51, 0.85, 2.0]
    t = np.arange(15) * 0.1
    obj, los_arr, tids, diag = extract_episode_los_tracks(dets, t, corridors[17], tracker_kind="deepsort", conf_thr=0.20)
    assert obj.shape == (15, 8, len(OBJ_FEAT_COLS))
    assert los_arr.shape == (15, len(LOS_FRAME_COLS))
    assert np.isfinite(obj).all() and np.isfinite(los_arr).all()
    obj_bt, los_bt, _, _ = extract_episode_los_tracks(dets, t, corridors[17], tracker_kind="bytetrack", conf_thr=0.20)
    assert obj_bt.shape == (15, 8, len(OBJ_FEAT_COLS)) and np.isfinite(los_bt).all()

    # Model invariance to junk in masked-out track slots (present == 0)
    mdl = GeomAwareTrajectoryTCN(len(OBJ_FEAT_COLS), len(LOS_FRAME_COLS), d=32, n_horizons=3)
    mdl.eval()
    x_obj_a = torch.zeros(2, 10, 8, len(OBJ_FEAT_COLS))
    x_obj_a[:, :, 0, 0] = 1.0  # slot 0 active
    x_obj_b = x_obj_a.clone()
    x_obj_b[:, :, 1:, 1:] = 99.0  # junk in inactive slots (present == 0)
    x_frm = torch.randn(2, 10, len(LOS_FRAME_COLS))
    with torch.no_grad():
        ya = mdl(x_obj_a, x_frm)
        yb = mdl(x_obj_b, x_frm)
    assert torch.allclose(ya, yb, atol=1e-5)


def test_hysteresis_confirm_filters_single_frame_spikes_and_atomic_write(tmp_path) -> None:
    t = np.arange(200) * 0.1
    blk = np.zeros(200, dtype=bool)
    blk[150:160] = True
    probs = np.full(200, 0.1, dtype=np.float32)
    probs[30] = 0.9  # isolated 1-frame spike FP
    probs[145:148] = 0.9  # 0.3s burst (< cooldown_s=0.5) right before onset -> 1 valid early warning
    mask = np.ones(200, dtype=bool)
    def _hyst_confirm(r: np.ndarray, thr: float, k: int) -> np.ndarray:
        if k <= 1:
            return r
        hit = (r >= thr).astype(int)
        consec = np.zeros_like(hit)
        for idx in range(len(hit)):
            consec[idx] = consec[idx - 1] + 1 if (hit[idx] and idx > 0) else hit[idx]
        return np.where(consec >= k, r, 0.0).astype(r.dtype)

    s_k1 = event_level_handoff_summary([(t, _hyst_confirm(probs, 0.5, 1), blk)], cfg=HandoffConfig(risk_threshold=0.5))
    s_k2 = event_level_handoff_summary([(t, _hyst_confirm(probs, 0.5, 2), blk)], cfg=HandoffConfig(risk_threshold=0.5))
    assert s_k1["false_alarms"] == 1
    assert s_k2["false_alarms"] == 0 and s_k2["n_success"] + s_k2["n_late"] == 1

    # Threshold determinism & atomic write
    y = np.array([0, 0, 1, 1, 0, 1], dtype=float)
    p = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.6], dtype=float)
    assert tune_threshold_val(y, p) == tune_threshold_val(y, p)
    out_j = tmp_path / "test_atomic.json"
    atomic_write_json({"ok": True}, out_j)
    assert out_j.exists()

