"""Phase 25 Regression Tests: causality of RF/Vision features, ASL loss, ReliabilityResidualFusion missing-modality invariance, and hysteresis policy."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from geosense.data.phase25_features import (
    POWER64_P25_COLS,
    VISION_P25_ALL_EXTRA_COLS,
    compute_causal_power64_p25,
    enrich_vision_p25_features,
)
from geosense.models.phase25_models import (
    BEVCorridorCNNPredictor,
    BeamGroupAttentionTCN,
    MultiScaleCameraNet,
    PerBeamTemporalCNN,
    Power64ResNetPredictor,
    ReliabilityResidualFusion,
    asymmetric_loss_masked,
    hysteresis_confirm_risk,
)


def test_p25_power64_strictly_causal() -> None:
    rng = np.random.default_rng(19)
    L = 50
    pwr = rng.uniform(0.05, 1.0, size=(L, 64)).astype(np.float32)
    pwr[:, 55:61] = np.nan
    dt = np.full(L, 0.111, dtype=np.float32)

    eng_a, seq_a = compute_causal_power64_p25(pwr, dt)
    pwr_b = pwr.copy()
    pwr_b[30:] = 800.0
    eng_b, seq_b = compute_causal_power64_p25(pwr_b, dt)

    assert list(eng_a.columns) == list(POWER64_P25_COLS)
    assert seq_a.shape == (L, 5, 64)
    assert np.allclose(eng_a.iloc[:30].to_numpy(), eng_b.iloc[:30].to_numpy(), atol=0.0, rtol=0.0)
    assert np.allclose(seq_a[:30], seq_b[:30], atol=0.0, rtol=0.0)


def test_p25_vision_strictly_causal() -> None:
    n = 35
    df = pd.DataFrame({
        "t_sec": np.arange(n) * 0.1,
        "cam_ok": np.ones(n, dtype=np.float32),
        "trk_center_vx": np.full(n, 0.01, dtype=np.float32),
        "trk_center_vy": np.zeros(n, dtype=np.float32),
        "trk_center_closing": np.linspace(0.0, 0.05, n).astype(np.float32),
        "vis_flow_center": np.full(n, 0.15, dtype=np.float32),
        "vis_flow_edge": np.full(n, 0.05, dtype=np.float32),
        "yolo_center_occ": np.where(np.arange(n) >= 10, 0.7, 0.0).astype(np.float32),
        "yolo_center_area": np.linspace(0.01, 0.1, n).astype(np.float32),
        "yolo_n_det": np.ones(n, dtype=np.float32) * 0.2,
        "yolo_veh_cnt": np.ones(n, dtype=np.float32) * 0.2,
        "yolo_min_cdist": np.full(n, 0.15, dtype=np.float32),
    })
    out_a = enrich_vision_p25_features(df)
    df_fut = df.copy()
    df_fut.loc[20:, "yolo_center_occ"] = 0.0
    df_fut.loc[20:, "yolo_center_area"] = 0.9
    out_b = enrich_vision_p25_features(df_fut)
    for col in VISION_P25_ALL_EXTRA_COLS:
        assert col in out_a.columns
        assert np.allclose(out_a[col].iloc[:20], out_b[col].iloc[:20], atol=0.0, rtol=0.0)


def test_reliability_residual_fusion_exact_missing_modality_invariance() -> None:
    mdl = ReliabilityResidualFusion("power", {"power": 25, "lidar_2d": 11}, d=32, n_out=3)
    mdl.eval()
    B, T = 6, 10
    xp = torch.randn(B, T, 25)
    xl_a = torch.randn(B, T, 11)
    xl_b = torch.randn(B, T, 11) * 100.0
    av = torch.zeros(B, T, 2)
    av[:, :, 0] = 1.0  # LiDAR completely absent

    with torch.no_grad():
        out_a = mdl({"power": xp, "lidar_2d": xl_a}, av)
        out_b = mdl({"power": xp, "lidar_2d": xl_b}, av)
    assert torch.allclose(out_a, out_b, atol=0.0, rtol=0.0)


def test_p25_models_losses_and_hysteresis() -> None:
    xb = torch.randn(4, 10, 5, 64)
    xe = torch.randn(4, 10, 25)
    for m in (
        PerBeamTemporalCNN(5, 25, d=32),
        BeamGroupAttentionTCN(5, 25, d=32),
        Power64ResNetPredictor(5, 25, head_kind="res_tcn", d=32),
        Power64ResNetPredictor(5, 25, head_kind="ssm", d=32),
    ):
        o = m(xb, xe)
        assert o.shape == (4, 3) and torch.isfinite(o).all()

    cam_m = MultiScaleCameraNet(43, d=36, head_kind="attn")
    assert cam_m(torch.randn(4, 10, 43)).shape == (4, 3)

    bev_m = BEVCorridorCNNPredictor(out=48, head_kind="gru", res_blocks=True)
    assert bev_m(torch.randn(4, 10, 2, 32, 32)).shape == (4, 3)

    y = torch.tensor([[1.0, float("nan"), 0.0], [0.0, 1.0, 0.0]])
    loss = asymmetric_loss_masked(torch.randn(2, 3), y)
    assert torch.isfinite(loss)

    # Single spike probability should be suppressed by confirm_steps=2; sustained excursion triggers
    r = hysteresis_confirm_risk(np.array([0.1, 0.6, 0.1, 0.5, 0.55, 0.3]), ema_alpha=1.0, enter_thr=0.45, exit_thr=0.25, confirm_steps=2)
    assert r[1] < 0.45 and r[4] >= 0.45
