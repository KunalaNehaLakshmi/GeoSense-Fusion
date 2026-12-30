"""Phase 24 Regression Tests: causality, boundary isolation, masking, imbalance, and static-GPS invariants."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from geosense.data.phase24_features import (
    POWER64_ENG_COLS,
    compute_causal_power64,
    compute_episode_dt_s,
    enrich_vision_temporal_continuity,
)
from geosense.models.phase24_models import (
    BEVSpatialAttention2DLidar,
    ClassBalancedBatchSampler,
    Power64HybridPredictor,
    masked_bce_with_options,
)


def test_power64_strictly_causal_no_future_leakage() -> None:
    rng = np.random.default_rng(7)
    L = 60
    pwr = rng.uniform(0.05, 0.5, size=(L, 64)).astype(np.float32)
    # Add realistic NaN edge beams as seen in s24-s29
    pwr[:, 54:62] = np.nan
    dt = np.full(L, 0.1, dtype=np.float32)

    eng_a, seq_a = compute_causal_power64(pwr, dt)

    # Corrupt future frames t >= 35 drastically; features for t < 35 must be bitwise identical
    pwr_b = pwr.copy()
    pwr_b[35:] = 999.0
    dt_b = dt.copy()
    dt_b[35:] = 0.45
    eng_b, seq_b = compute_causal_power64(pwr_b, dt_b)

    assert list(eng_a.columns) == list(POWER64_ENG_COLS)
    assert np.allclose(eng_a.iloc[:35].to_numpy(), eng_b.iloc[:35].to_numpy(), atol=0.0, rtol=0.0)
    assert np.allclose(seq_a[:35], seq_b[:35], atol=0.0, rtol=0.0)


def test_power64_scale_invariance_across_deployments() -> None:
    rng = np.random.default_rng(11)
    L = 40
    base = rng.uniform(0.02, 0.2, size=(L, 64)).astype(np.float32)
    base[25:] *= 0.25  # 6 dB blockage fade
    scaled = base * 6.0  # Simulate s17 (~0.17) vs s27 (~1.08) scale shift
    dt = np.full(L, 0.1, dtype=np.float32)

    eng1, seq1 = compute_causal_power64(base, dt)
    eng2, seq2 = compute_causal_power64(scaled, dt)

    # Relative attenuation & concentration channels must be invariant under constant multiplicative scaling
    assert np.allclose(eng1["p64_rel_atten_20"], eng2["p64_rel_atten_20"], atol=1e-4)
    assert np.allclose(eng1["p64_conc_top1"], eng2["p64_conc_top1"], atol=1e-4)
    assert np.allclose(seq1[:, 0, :], seq2[:, 0, :], atol=1e-4)


def test_vision_continuity_strictly_causal_and_dt_normalized() -> None:
    n = 40
    df = pd.DataFrame(
        {
            "t_sec": np.arange(n) * 0.2,  # 5 Hz as in s21
            "cam_ok": np.ones(n, dtype=np.float32),
            "trk_center_vx": np.full(n, 0.02, dtype=np.float32),
            "trk_center_vy": np.zeros(n, dtype=np.float32),
            "trk_center_closing": np.full(n, 0.01, dtype=np.float32),
            "vis_flow_center": np.full(n, 0.2, dtype=np.float32),
            "yolo_center_occ": np.where(np.arange(n) >= 20, 0.8, 0.0).astype(np.float32),
            "yolo_center_area": np.where(np.arange(n) >= 20, 0.05, 0.0).astype(np.float32),
            "yolo_n_det": np.where(np.arange(n) >= 20, 0.2, 0.0).astype(np.float32),
            "yolo_min_cdist": np.where(np.arange(n) >= 20, 0.1, 1.0).astype(np.float32),
        }
    )
    out_a = enrich_vision_temporal_continuity(df)
    df_fut = df.copy()
    df_fut.loc[25:, "yolo_center_occ"] = 0.0
    out_b = enrich_vision_temporal_continuity(df_fut)

    assert np.allclose(out_a["vis_occ_ema3"].iloc[:25], out_b["vis_occ_ema3"].iloc[:25], atol=0.0)
    # At dt=0.2s (5 Hz), per-10Hz-equivalent speed scale is 0.1 / 0.2 = 0.5x frame delta
    assert np.allclose(out_a["vis_vx_per_s"], 0.01, atol=1e-5)


def test_masked_bce_and_sampler_edge_cases() -> None:
    logits = torch.randn(16, 3, requires_grad=True)
    y = torch.full((16, 3), float("nan"))
    y[:8, 0] = 0.0
    y[0, 0] = 1.0
    y[4:12, 1] = 0.0
    y[5, 1] = 1.0
    pw = torch.tensor([30.0, 16.0, 8.0])

    loss = masked_bce_with_options(logits, y, pw, focal_gamma=1.5, hard_neg_topk_frac=0.25)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # All-NaN edge case must return finite 0 loss without NaN
    y_all_nan = torch.full((4, 3), float("nan"))
    l_nan = masked_bce_with_options(torch.zeros(4, 3), y_all_nan, pw)
    assert float(l_nan) == 0.0

    y_np = np.zeros((100, 3), dtype=np.float32)
    y_np[:5, 1] = 1.0
    batches = list(ClassBalancedBatchSampler(y_np, batch_size=20, pos_frac=0.25, seed=0))
    assert len(batches) == 5
    for b in batches:
        assert (y_np[b].max(axis=1) > 0.5).sum() >= 5


def test_phase24_models_forward_shapes() -> None:
    x_beam = torch.randn(4, 10, 3, 64)
    x_eng = torch.randn(4, 10, 17)
    for sp in ("cnn", "attn"):
        for hd in ("gru", "tcn"):
            m = Power64HybridPredictor(spatial_kind=sp, head_name=hd, in_beam_ch=3, eng_dim=17, d=32, n_out=3)
            out = m(x_beam, x_eng)
            assert out.shape == (4, 3) and torch.isfinite(out).all()

    bev_att = BEVSpatialAttention2DLidar(in_channels=2, out=48)
    z = bev_att(torch.randn(4, 2, 32, 32))
    assert z.shape == (4, 48) and torch.isfinite(z).all()
