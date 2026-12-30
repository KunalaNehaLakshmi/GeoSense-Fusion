"""Phase 23 comprehensive tests: official VABT/.mat schema, split leakage purge, memory budget & training smoke."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import torch

from geosense.data.radar_blockage import (
    build_radar_blockage_models,
    build_radar_splits_and_manifest,
    compute_causal_future_horizons,
    compute_pos_weight,
    discover_radar_blockage_dataset,
    estimate_radar_memory_report,
    load_vabt_dataset,
)
from geosense.models.trainer import _masked_bce

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase23_radar_blockage import run_radar_blockage_benchmark


def _make_official_vabt_scenario(scen_dir: Path, n_frames: int = 44, rng_seed: int = 7, inject_bad_rows: bool = False) -> None:
    rng = np.random.default_rng(rng_seed)
    iq = (rng.normal(size=(n_frames, 4, 64, 32)) + 1j * rng.normal(size=(n_frames, 4, 64, 32))).astype(np.complex64)
    (scen_dir / "Radar").mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(scen_dir / "Radar" / "radar_data.mat", {"data": iq})

    # Underlying ground-truth stream to construct official x_1..x_8 + blockage_1..10 rows cleanly
    base_b = np.zeros(n_frames + 12, dtype=int)
    base_b[[12, 13, 24, 25, 34, 35]] = 1

    rows = []
    for idx, end_frame in enumerate(range(8, n_frames + 1), start=1):
        row = {"index": idx}
        for k in range(1, 9):
            row[f"x_{k}"] = end_frame - (8 - k)  # 1-based consecutive window
        for h in range(1, 11):
            row[f"blockage_{h}"] = int(base_b[end_frame - 1 + h])
        rows.append(row)

    if inject_bad_rows:
        # 1) Out-of-range x_8 (> n_frames)
        bad_oor = dict(rows[-1]); bad_oor["index"] = len(rows) + 1; bad_oor["x_8"] = n_frames + 50
        # 2) Duplicate x index (x_7 == x_8)
        bad_dup = dict(rows[-1]); bad_dup["index"] = len(rows) + 2; bad_dup["x_7"] = bad_dup["x_8"]
        # 3) Invalid blockage_2 = -1 (must become NaN so Future-5 & Future-10 are NaN, NOT silently 0!)
        bad_lbl = dict(rows[2]); bad_lbl["index"] = len(rows) + 3; bad_lbl["blockage_2"] = -1
        for k in range(1, 11):
            if k != 2:
                bad_lbl[f"blockage_{k}"] = 0
        rows.extend([bad_oor, bad_dup, bad_lbl])

    pd.DataFrame(rows).to_csv(scen_dir / "blockage_status.csv", index=False)


def test_official_multi_scenario_vabt_zip_discovery_and_splits(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    src_tree = tmp_path / "vabt_build"
    for sid in (24, 25, 26, 27):
        _make_official_vabt_scenario(src_tree / f"scenario{sid}", n_frames=40, rng_seed=sid, inject_bad_rows=(sid == 24))

    vabt_zip = raw_dir / "VABT.zip"
    with zipfile.ZipFile(vabt_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in src_tree.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(src_tree))

    disc_zip = discover_radar_blockage_dataset([raw_dir])
    assert disc_zip.available and disc_zip.layout == "zip"

    ext_dir = tmp_path / "extracted"
    with zipfile.ZipFile(vabt_zip) as zf:
        zf.extractall(ext_dir)
    disc_dir = discover_radar_blockage_dataset([ext_dir])
    assert disc_dir.available and disc_dir.layout == "vabt_extracted"
    assert len(disc_dir.scenario_dirs) == 4  # ALL 4 scenarios discovered, not just the first!

    ds = load_vabt_dataset(ext_dir, seq_len=8, cache_dir=tmp_path / "cache")
    assert len(ds["per_scenario_stats"]) == 4
    s24_stat = [s for s in ds["per_scenario_stats"] if s["scenario_id"] == 24][0]
    assert s24_stat["rejected_out_of_range_or_nan_x"] == 1
    assert s24_stat["rejected_duplicate_or_noninc_x"] == 1
    assert s24_stat["invalid_label_entries"] == 1

    # Verify -1 invalid blockage_2 propagated NaN into Future-5 and Future-10 (never silently became 0)
    last_s24_idx = np.flatnonzero(ds["scenario_ids"] == 24)[-1]
    assert ds["y"][last_s24_idx, 0] == 0.0
    assert np.isnan(ds["y"][last_s24_idx, 1]) and np.isnan(ds["y"][last_s24_idx, 2])

    # Verify Future-5 == max(blockage_1..5) and Future-10 == max(blockage_1..10) on scenario25
    df25 = pd.read_csv(ext_dir / "scenario25" / "blockage_status.csv")
    s25_mask = ds["scenario_ids"] == 25
    np.testing.assert_allclose(ds["y"][s25_mask, 0], df25["blockage_1"].to_numpy(np.float32))
    np.testing.assert_allclose(ds["y"][s25_mask, 1], df25[[f"blockage_{k}" for k in range(1, 6)]].max(axis=1).to_numpy(np.float32))
    np.testing.assert_allclose(ds["y"][s25_mask, 2], df25[[f"blockage_{k}" for k in range(1, 11)]].max(axis=1).to_numpy(np.float32))

    splits = build_radar_splits_and_manifest(ds, horizon_max=10)
    m = splits["manifest"]
    assert m["strategy"] == "scenario_separated"
    assert m["leakage_checks"]["zero_leakage_verified"] is True
    assert set(m["splits"]["train"]["scenario_ids"]).isdisjoint(m["splits"]["val"]["scenario_ids"])
    assert set(m["splits"]["train"]["scenario_ids"]).isdisjoint(m["splits"]["test"]["scenario_ids"])
    assert set(m["splits"]["val"]["scenario_ids"]).isdisjoint(m["splits"]["test"]["scenario_ids"])


def test_raw_current_format_invalid_labels_and_chronological_purged_split(tmp_path):
    n = 150
    rng = np.random.default_rng(11)
    iq = (rng.normal(size=(n, 4, 64, 32)) + 1j * rng.normal(size=(n, 4, 64, 32))).astype(np.complex64)
    (tmp_path / "scenario30" / "Radar").mkdir(parents=True)
    scipy.io.savemat(tmp_path / "scenario30" / "Radar" / "radar_data.mat", {"data": iq})
    blocked = np.zeros(n, dtype=int)
    blocked[[30, 31, 70, 71, 118]] = 1
    blocked[50] = -1  # invalid label must become NaN, NOT 0
    pd.DataFrame({"index": np.arange(1, n + 1), "blockage": blocked}).to_csv(
        tmp_path / "scenario30" / "blockage_status.csv", index=False
    )

    y_raw, n_inv = compute_causal_future_horizons(blocked, horizons=(1, 5, 10))
    assert n_inv == 1
    assert np.isnan(y_raw[45, 1]) and np.isnan(y_raw[40, 2])  # any future window spanning idx 50 (-1) is NaN

    ds = load_vabt_dataset(tmp_path, seq_len=8, cache_dir=tmp_path / "cache")
    sp = build_radar_splits_and_manifest(ds, horizon_max=10)
    man = sp["manifest"]
    assert man["strategy"] == "chronological_purged_gap"
    assert man["purged_boundary_samples"] >= 40  # >=10 pre & >=10 post at BOTH boundaries
    assert man["leakage_checks"]["zero_leakage_verified"] is True
    assert all(v == 0 for v in man["leakage_checks"]["input_frame_overlap"].values())
    assert all(v == 0 for v in man["leakage_checks"]["future_target_overlap"].values())


def test_pos_weight_safety_and_memory_estimate():
    y_edge = np.array([
        [0.0, 1.0, np.nan],
        [0.0, 0.0, np.nan],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ], dtype=np.float32)
    pw = compute_pos_weight(y_edge, max_weight=20.0)
    assert np.isfinite(pw).all()
    assert pw[0] == 1.0  # all-negative fallback = 1.0 (no zero division)
    assert abs(pw[1] - 3.0) < 1e-5
    loss = _masked_bce(torch.zeros((4, 3)), torch.as_tensor(y_edge), torch.as_tensor(pw))
    assert torch.isfinite(loss)

    mem = estimate_radar_memory_report(n_frames=14666, n_windows=14600, seq_len=8, batch_size=64, cache_dtype="float16")
    assert mem["memmap_cache_mb"] < mem["eager_windowed_mb"] * 0.1
    assert mem["gpu_batch_mb"] < 30.0


def test_synthetic_training_smoke_all_three_radar_architectures(tmp_path):
    raw_dir = tmp_path / "raw"
    tree = tmp_path / "vabt"
    for sid in (24, 25, 26, 27):
        _make_official_vabt_scenario(tree / f"scenario{sid}", n_frames=36, rng_seed=sid, inject_bad_rows=False)
    raw_dir.mkdir()
    with zipfile.ZipFile(raw_dir / "VABT.zip", "w") as zf:
        for p in tree.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(tree))

    out_dir = tmp_path / "smoke_out"
    res = run_radar_blockage_benchmark(
        data_root=raw_dir,
        extract_dir=tmp_path / "ext",
        out_dir=out_dir,
        epochs=1,
        seeds=(42,),
        batch_size=8,
        data_provenance="synthetic_smoke",
    )
    assert res["status"].startswith("Synthetic training tested")
    assert len(res["per_scenario_stats"]) == 4
    assert (out_dir / "split_manifest.json").exists()
    for mname in ("radar_cnn_gru", "radar_cnn_tcn", "radar_transformer"):
        run0 = res["models_evaluated"][mname]["seeds"][0]
        assert run0["reload_max_abs_diff"] < 1e-6
        assert Path(run0["checkpoint"]).exists()
        assert len(run0["checkpoint_sha256"]) == 64
        for hcol in ("future_1", "future_5", "future_10"):
            assert hcol in run0["combined_test"]
