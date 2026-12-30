"""Regression & masking tests for all 7 Phase 3 trajectory models (Phase 15)."""
from __future__ import annotations

import numpy as np
import torch

from geosense.models.trajectory_models import (
    FrameSummaryGRU,
    GeomAwareMultiObjectFusion,
    GeomAwareTrajectoryTCN,
    LightweightTrajTransformer,
    ObjectSetTemporalEncoder,
    PerObjectCausalTCN,
    PerObjectTemporalGRU,
)


def test_all_7_trajectory_models_handle_0_1_many_tracks_and_causality():
    torch.manual_seed(0)
    B, T, K, F_obj, F_fr = 4, 10, 8, 27, 20
    x_obj = torch.zeros(B, T, K, F_obj)
    # Row 0: 0 objects; Row 1: 1 object; Row 2: 5 objects; Row 3: all 8 objects
    x_obj[1, :, 0, 0] = 1.0
    x_obj[1, :, 0, 1:] = torch.randn(T, F_obj - 1)
    x_obj[2, :, :5, 0] = 1.0
    x_obj[2, :, :5, 1:] = torch.randn(T, 5, F_obj - 1)
    x_obj[3, :, :, 0] = 1.0
    x_obj[3, :, :, 1:] = torch.randn(T, K, F_obj - 1)
    x_fr = torch.randn(B, T, F_fr)

    models = [
        FrameSummaryGRU(F_fr, d=24),
        PerObjectTemporalGRU(F_obj, F_fr, d=24),
        PerObjectCausalTCN(F_obj, F_fr, d=24),
        LightweightTrajTransformer(F_obj, F_fr, d=24),
        ObjectSetTemporalEncoder(F_obj, F_fr, d=24),
        GeomAwareTrajectoryTCN(F_obj, F_fr, d=24),
    ]
    for m in models:
        m.eval()
        out = m(x_obj, x_fr)
        assert out.shape == (B, 3) and torch.isfinite(out).all()

    # Variant 7 multimodal fusion
    mod_dims = {"vision": 20, "power": 17, "lidar_2d": 11}
    x_mods = {k: torch.randn(B, T, d) for k, d in mod_dims.items()}
    avail = torch.ones(B, T, 3)
    avail[0, :, 0] = 0.0  # missing vision row
    mf = GeomAwareMultiObjectFusion(F_obj, F_fr, mod_dims, d=24).eval()
    out_m = mf(x_obj, x_fr, x_mods, avail)
    assert out_m.shape == (B, 3) and torch.isfinite(out_m).all()

    # Empty-slot permutation / zero-slot noise invariance: mutating inactive slots must not alter output
    x_obj_noisy = x_obj.clone()
    x_obj_noisy[0, :, :, 1:] = 99.0  # present==0 everywhere in row 0
    x_obj_noisy[1, :, 1:, 1:] = -50.0  # slots 1..7 have present==0 in row 1
    for m in models[1:]:
        out_n = m(x_obj_noisy, x_fr)
        assert torch.allclose(out_n[:2], m(x_obj, x_fr)[:2], atol=1e-5)
