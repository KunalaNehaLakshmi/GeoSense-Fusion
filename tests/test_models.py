import numpy as np, torch
from geosense.models.fusion import MaskedTransformerFusion, GatedFusion, ConcatFusion
from geosense.models.fusion_model import FusionTemporalModel
from geosense.models.temporal import SelectiveSSMBlock
from geosense.models.trainer import TrainConfig, fit, predict_proba, build_arrays, drop_modalities, export_model, horizon_metrics
import pandas as pd, json

DIMS = {"a": 6, "b": 6, "c": 3}


def test_all_fusion_head_combinations_finite_even_if_everything_missing():
    x = {k: torch.randn(4, 10, v) for k, v in DIMS.items()}; av = torch.ones(4, 10, 3); av[0] = 0
    for f in ("concat", "gated", "transformer"):
        for h in ("gru", "cnn_lstm", "ssm"):
            o = FusionTemporalModel(DIMS, f, h)(x, av); assert o.shape == (4, 3) and torch.isfinite(o).all()


def test_masked_modality_content_cannot_influence_transformer_output():
    torch.manual_seed(0); f = MaskedTransformerFusion(3, 16).eval(); tok = torch.randn(5, 3, 16); av = torch.ones(5, 3); av[:, 1] = 0
    tok2 = tok.clone(); tok2[:, 1] = torch.randn(5, 16) * 100                  # garbage in the *missing* modality
    assert torch.allclose(f(tok, av), f(tok2, av), atol=1e-5)


def test_gated_fusion_ignores_missing_modality():
    g = GatedFusion(3, 16).eval(); tok = torch.randn(5, 3, 16); av = torch.ones(5, 3); av[:, 2] = 0; tok2 = tok.clone(); tok2[:, 2] = 50.0
    assert torch.allclose(g(tok, av), g(tok2, av), atol=1e-5)


def test_ssm_block_is_causal():
    torch.manual_seed(0); b = SelectiveSSMBlock(16).eval(); x = torch.randn(2, 10, 16); y1 = b(x)
    x2 = x.clone(); x2[:, 7:] += 5.0; y2 = b(x2)
    assert torch.allclose(y1[:, :7], y2[:, :7], atol=1e-5) and not torch.allclose(y1[:, 7:], y2[:, 7:])


def _toy(n=600, T=10, seed=0):
    rng = np.random.default_rng(seed); y = (rng.random(n) < 0.3).astype(np.float32)
    sig = rng.normal(0, 1, (n, T, 6)).astype(np.float32); sig[:, :, 0] += 2.0 * y[:, None]               # informative modality 'a'
    noise = rng.normal(0, 1, (n, T, 6)).astype(np.float32); other = rng.normal(0, 1, (n, T, 3)).astype(np.float32)
    return {"x": {"a": sig, "b": noise, "c": other}, "y": np.c_[y, y, y], "avail": np.ones((n, T, 3), np.float32), "meta": np.zeros((n, 3)), "names": ["a", "b", "c"]}


def test_training_learns_resumes_and_calibrates(tmp_path):
    tr, va, te = _toy(seed=0), _toy(300, seed=1), _toy(300, seed=2)
    m = FusionTemporalModel(DIMS, "transformer", "ssm", d=24); fit(m, tr, va, TrainConfig(epochs=8, seed=0), ckpt_path=tmp_path / "ck.pt")
    p = predict_proba(m, te); met = horizon_metrics(te["y"], p)["y_0.5"]
    assert met["ap"] > 0.9 and met["ece"] < 0.1
    # resume: same fingerprint -> already-finished run is restored (no re-training from scratch)
    m2 = FusionTemporalModel(DIMS, "transformer", "ssm", d=24); h = fit(m2, tr, va, TrainConfig(epochs=8, seed=0), ckpt_path=tmp_path / "ck.pt")
    assert len(h) >= 1 and abs(predict_proba(m2, te) - p).max() < 1e-4


def test_modality_dropout_training_keeps_working_when_noise_sensor_removed():
    tr, va, te = _toy(seed=0), _toy(300, seed=1), _toy(300, seed=2)
    m = FusionTemporalModel(DIMS, "transformer", "gru", d=24); fit(m, tr, va, TrainConfig(epochs=8, modality_dropout=0.3))
    full = horizon_metrics(te["y"], predict_proba(m, te))["y_0.5"]["ap"]
    no_noise = horizon_metrics(te["y"], predict_proba(m, drop_modalities(te, ["b", "c"])))["y_0.5"]["ap"]
    assert full > 0.9 and no_noise > 0.85


def test_export_writes_artifacts(tmp_path):
    m = FusionTemporalModel(DIMS, "gated", "gru", d=16); m.calibration = {"a": [1, 1, 1], "b": [0, 0, 0]}
    d = export_model(m, tmp_path / "exp", {"a": list("abcdef"), "b": list("ghijkl"), "c": list("mno")})
    spec = json.loads((d / "model_spec.json").read_text()); assert (d / "model_state.pt").exists() and spec["fusion"] == "gated" and "torchscript" in spec


def test_windows_never_cross_sequences_and_skip_blocked_rows():
    def df(seq, n=30):
        return pd.DataFrame({"seq": seq, "blocked": [0] * 20 + [1] * 10, "f": np.arange(n, dtype=float) + 1000 * seq,
                             "y_0.1": [0.] * n, "y_0.5": [np.nan] * n, "y_1": [np.nan] * n})
    d = build_arrays([df(1), df(2)], {"m": ["f"]}, T=5)
    xs = d["x"]["m"][:, :, 0]; assert all((row // 1000 == row[0] // 1000).all() for row in xs)     # window stays inside one sequence
    assert (d["meta"][:, 2] == 0).all()                                                               # blocked rows excluded


def test_resume_of_a_finished_run_is_idempotent(tmp_path):
    tr, va, te = _toy(seed=0), _toy(300, seed=1), _toy(300, seed=2)
    cfg = TrainConfig(epochs=30, patience=2, seed=0)                       # early-stops well before 30 epochs
    m1 = FusionTemporalModel(DIMS, "concat", "gru", d=16); h1 = fit(m1, tr, va, cfg, ckpt_path=tmp_path / "c.pt"); p1 = predict_proba(m1, te)
    m2 = FusionTemporalModel(DIMS, "concat", "gru", d=16); h2 = fit(m2, tr, va, cfg, ckpt_path=tmp_path / "c.pt"); p2 = predict_proba(m2, te)
    assert len(h2) == len(h1) and abs(p1 - p2).max() < 1e-6                # v0.4 re-trained one extra epoch on every resume
