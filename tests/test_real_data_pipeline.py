"""Phase 14: Unit and real-data integration tests for DeepSense6G parsing, preprocessing, splits, and models."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from geosense.data.real_dataset import (
    assign_contiguous_episodes,
    discover_source,
    parse_blockage_value,
    parse_gps_text,
    parse_power_text,
    parse_utc_timestamp_series,
    summarize_2d_lidar,
    summarize_power_vector,
)
from geosense.data.real_features import (
    GPS_FEATS,
    LIDAR_FEATS,
    POWER_FEATS,
    VISION_FEATS,
    apply_norm_stats,
    enrich_episode_causal_features,
    fit_norm_stats,
)
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.trainer import TrainConfig, build_arrays, fit, predict_proba


def test_blockage_power_and_gps_parsers():
    assert parse_blockage_value("0")[0] == 0.0
    assert parse_blockage_value("0.0")[0] == 0.0
    assert parse_blockage_value("351.0") == (1.0, 351.0)
    assert np.isnan(parse_blockage_value("-1.0")[0])
    assert np.isnan(parse_blockage_value("")[0])

    arr, n_nan = parse_power_text("0.1\n0.2\nnan\n0.4\n")
    assert len(arr) == 4 and n_nan == 1
    summ = summarize_power_vector(arr)
    assert summ["pwr_valid"] == 1.0 and abs(summ["pwr_max"] - 0.4) < 1e-5

    lat, lon, ok = parse_gps_text("33.4196\n-111.9289")
    assert ok and abs(lat - 33.4196) < 1e-5
    assert not parse_gps_text("0.0\n0.0")[2]


def test_episode_splitting_breaks_on_timestamp_gaps():
    df = pd.DataFrame({
        "seq_index": [1, 1, 1, 1],
        "time_stamp[UTC]": ["['07-00-00-0']", "['07-00-00-100']", "['07-02-00-0']", "['07-02-00-100']"],
    })
    out = assign_contiguous_episodes(df, scenario_id=24, gap_threshold_s=2.0)
    assert out["episode_id"].nunique() == 2
    assert out["t_sec"].iloc[2] == 0.0


def test_2d_lidar_summary_and_absent_modality_masking():
    raw = np.array([[2.0, 0.0], [5.0, 0.5], [0.0, 1.0]])
    scr = np.array([[2.0, 0.0], [2.2, 0.05], [2.1, -0.05], [0.0, 1.0]])
    res = summarize_2d_lidar(raw, scr)
    assert res["lid_ok"] == 1.0
    assert res["lid_scr_n_clusters"] > 0.0
    assert summarize_2d_lidar(None, None)["lid_ok"] == 0.0


def test_causal_features_and_training_only_normalization():
    ep = pd.DataFrame({
        "scenario_id": [17] * 15,
        "sample_index": np.arange(15),
        "seq": [17000] * 15,
        "episode_id": ["s17_seq1_ep000"] * 15,
        "t_sec": np.arange(15) * 0.2,
        "has_timestamp": [True] * 15,
        "blocked": [0] * 10 + [1] * 3 + [0] * 2,
        "pwr_valid": [1.0] * 15,
        "pwr_max": [0.8] * 10 + [0.05] * 3 + [0.8] * 2,
        "pwr_mean": [0.2] * 15,
        "pwr_std": [0.1] * 15,
        "pwr_min": [0.01] * 15,
        "pwr_sum": [12.0] * 15,
        "pwr_top3_mean": [0.7] * 15,
        "pwr_best_beam": [0.5] * 15,
        "pwr_entropy": [0.4] * 15,
        "gps_ok": [1.0] * 15,
        "gps_dx_m": np.linspace(0, 14, 15),
        "gps_dy_m": np.zeros(15),
        "gps_dist_m": np.linspace(0, 14, 15),
        "lid_ok": [0.0] * 15,
        **{c: np.zeros(15) for c in LIDAR_FEATS},
        "cam_ok": [0.0] * 15,
        **{c: np.zeros(15) for c in VISION_FEATS},
    })
    enriched = enrich_episode_causal_features(ep, horizons=(0.5, 1.0, 2.0))
    assert np.isnan(enriched["y_2"].iloc[-1])  # truncated tail is NaN, never fabricated 0
    assert enriched["y_0.5"].iloc[8] == 1.0    # sees blockage at step 10 (0.4s ahead)

    fg = {"power": POWER_FEATS, "gps": GPS_FEATS, "lidar_2d": LIDAR_FEATS, "vision": VISION_FEATS}
    av = {"power": "pwr_valid", "gps": "gps_ok", "lidar_2d": "lid_ok", "vision": "cam_ok"}
    stats = fit_norm_stats([enriched], fg, av)
    normed = apply_norm_stats([enriched], stats, fg, av)[0]
    assert (normed[LIDAR_FEATS].to_numpy() == 0.0).all()  # unavailable modality stays exact 0.0


def test_enrich_episode_causal_no_future_leakage_even_with_leading_invalid():
    ep = pd.DataFrame({
        "scenario_id": [17] * 15,
        "sample_index": np.arange(15),
        "seq": [17000] * 15,
        "episode_id": ["s17_seq1_ep000"] * 15,
        "t_sec": np.arange(15) * 0.2,
        "has_timestamp": [True] * 15,
        "blocked": [0] * 15,
        "pwr_valid": [0.0, 0.0] + [1.0] * 13,
        "pwr_max": [99.0, 99.0, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3] + [0.9] * 7,
        "pwr_mean": [0.2] * 15, "pwr_std": [0.1] * 15, "pwr_min": [0.01] * 15,
        "pwr_sum": [12.0] * 15, "pwr_top3_mean": [0.7] * 15, "pwr_best_beam": [0.5] * 15, "pwr_entropy": [0.4] * 15,
        "gps_ok": [1.0] * 15, "gps_dx_m": np.linspace(0, 14, 15), "gps_dy_m": np.zeros(15), "gps_dist_m": np.linspace(0, 14, 15),
        "lid_ok": [0.0] * 15, **{c: np.zeros(15) for c in LIDAR_FEATS},
        "cam_ok": [0.0] * 15, **{c: np.zeros(15) for c in VISION_FEATS},
    })
    ep_pert = ep.copy()
    ep_pert.loc[8:, "pwr_max"] = 123.4
    ep_pert.loc[8:, "gps_dx_m"] = -999.0
    ep_pert.loc[2:7, "pwr_max"] = ep.loc[2:7, "pwr_max"]  # past unchanged

    # Also test perturbing first valid frame when leading frames are invalid (proves no bfill)
    ep_lead = ep.copy()
    ep_lead_pert = ep.copy()
    ep_lead_pert.loc[2:, "pwr_max"] = 50.0

    a = enrich_episode_causal_features(ep, horizons=(0.5, 1.0, 2.0))
    b = enrich_episode_causal_features(ep_pert, horizons=(0.5, 1.0, 2.0))
    c = enrich_episode_causal_features(ep_lead, horizons=(0.5, 1.0, 2.0))
    d = enrich_episode_causal_features(ep_lead_pert, horizons=(0.5, 1.0, 2.0))

    feat_cols = [col for col in POWER_FEATS + GPS_FEATS if col in a.columns]
    pd.testing.assert_frame_equal(a.iloc[:8][feat_cols], b.iloc[:8][feat_cols])
    pd.testing.assert_frame_equal(c.iloc[:2][feat_cols], d.iloc[:2][feat_cols])


def test_real_model_forward_and_checkpoint(tmp_path):
    dims = {"power": len(POWER_FEATS), "gps": len(GPS_FEATS), "lidar_2d": len(LIDAR_FEATS), "vision": len(VISION_FEATS)}
    n = 64
    rng = np.random.default_rng(0)
    y = (rng.random((n, 3)) < 0.25).astype(np.float32)
    x = {k: rng.normal(0, 1, (n, 10, d)).astype(np.float32) for k, d in dims.items()}
    av = np.ones((n, 10, 4), dtype=np.float32)
    av[:, :, 2] = 0.0  # missing lidar_2d
    data = {"x": x, "y": y, "avail": av, "meta": np.zeros((n, 3)), "names": list(dims)}
    mdl = FusionTemporalModel(dims, fusion="transformer", head="gru", d=24, n_horizons=3)
    ckpt = tmp_path / "real_ckpt.pt"
    fit(mdl, data, data, TrainConfig(epochs=2, batch_size=16, seed=0), ckpt_path=ckpt)
    p = predict_proba(mdl, data)
    assert p.shape == (n, 3) and np.isfinite(p).all() and ckpt.exists()


def test_gated_fusion_fp16_amp_no_overflow():
    from geosense.models.fusion import GatedFusion
    g = GatedFusion(4, 16).eval()
    tok = torch.randn(4, 4, 16, dtype=torch.float16)
    av = torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 0]], dtype=torch.float16)
    out = g(tok.float(), av)  # fp32 baseline
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_amp = g(tok.bfloat16(), av)
    # Direct fp16 token test (simulating CUDA fp16 autocast)
    tok16 = tok.clone()
    s = g.score[0] if hasattr(g.score, "__getitem__") else g.score
    g16 = GatedFusion(4, 16).half().eval()
    out16 = g16(tok16, av)
    assert torch.isfinite(out).all() and torch.isfinite(out_amp).all() and torch.isfinite(out16).all()
    assert (out16[1] == g16.out(torch.zeros(1, 16, dtype=torch.float16))).all()


@pytest.mark.skipif(not Path("data/extracted/scenario21/scenario21.csv").exists(), reason="Extracted scenario21 not present")
def test_real_extracted_scenario21_subset():
    with discover_source(21) as src:
        df = src.read_csv()
        assert len(df) == 20000
        key_img, _ = src.resolve_member(df["unit1_rgb"].iloc[0])
        key_pwr, _ = src.resolve_member(df["unit1_pwr_60ghz"].iloc[0])
        key_lbl, _ = src.resolve_member(df["unit1_blockage"].iloc[0])
        assert key_img and key_pwr and key_lbl
        arr, n_nan = parse_power_text(src.read_text(key_pwr))
        assert len(arr) == 64 and n_nan == 0
