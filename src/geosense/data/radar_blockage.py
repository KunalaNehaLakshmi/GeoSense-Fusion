"""Official DeepSense6G Radar-Aided Blockage Prediction Loader & Models (Scenario 30 / VABT schema).

Supports multi-scenario VABT / Scenario30 layouts without touching Phase 21/22 pipelines:
1. Extracted multi-scenario VABT or Scenario30 directory tree (`<scen>/Radar/radar_data.mat` + `<scen>/blockage_status.csv`)
   using official `x_1..x_T` 1-based input indices and `blockage_1..blockage_10` future columns.
2. Separate single-CSV current-frame format (`scenario30_single_full.csv` or `blockage_status.csv` with a single current `blockage` column).

Guarantees:
- Never modifies or leaks Phase 21/22 checkpoints or Scenarios 09 / 31-34 beam labels as blockage.
- Rejects out-of-range, duplicate, non-increasing, or NaN `x_i` sample indices.
- Validates labels strictly in `{0, 1}` or `np.nan`; invalid labels like `-1` never silently become `0`.
- Enforces scenario-separated splits when >= 3 scenarios exist, or 10-step pre/post boundary purging on single sequences.
- Uses memory-mapped per-frame `(3, 64, 64)` tensors + lazy `Dataset` window slicing (compatible with 16 GB RAM / 6 GB VRAM).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.io
import torch
from torch.utils.data import Dataset

from geosense.models.sensor_encoders import Radar2DCNNEncoder, RadarTransformerEncoder, SensorTemporalPredictor
from geosense.sensors.radar import extract_radar_features_and_map

RADAR_BLOCKAGE_HORIZONS = (1, 5, 10)  # Official Future-1, Future-5, Future-10 steps (~110 ms/step)
RADAR_BLOCKAGE_COLS = [f"future_{h}" for h in RADAR_BLOCKAGE_HORIZONS]


@dataclass(frozen=True)
class RadarBlockageDiscovery:
    available: bool
    source_path: str | None
    layout: str
    scenario_dirs: tuple[str, ...]
    reason: str


def discover_radar_blockage_dataset(search_roots: Iterable[str | Path]) -> RadarBlockageDiscovery:
    """Locate official Radar-aided blockage archives or ALL scenario directories inside an extracted VABT root."""
    candidates = ("VABT.zip", "Scenario30_v2.zip", "scenario30.zip", "scenario30_dev.zip")
    for root in search_roots:
        p = Path(root)
        if not p.exists():
            continue
        for cname in candidates:
            hit = p / cname
            if hit.exists():
                return RadarBlockageDiscovery(True, str(hit), "zip", (), f"Found archive {hit}")

        vabt_dirs: list[str] = []
        for sub in sorted(p.rglob("blockage_status.csv")):
            radar_mat = sub.parent / "Radar" / "radar_data.mat"
            if radar_mat.exists():
                vabt_dirs.append(str(sub.parent))
        if vabt_dirs:
            return RadarBlockageDiscovery(
                True,
                str(p),
                "vabt_extracted",
                tuple(sorted(set(vabt_dirs))),
                f"Discovered {len(vabt_dirs)} scenario directories under {p}",
            )

        single_dirs = [str(sub.parent) for sub in sorted(p.rglob("scenario30_single_full.csv"))]
        if single_dirs:
            return RadarBlockageDiscovery(
                True,
                str(p),
                "scenario30_single_csv",
                tuple(sorted(set(single_dirs))),
                f"Discovered {len(single_dirs)} single-CSV Scenario 30 directories under {p}",
            )

    return RadarBlockageDiscovery(
        False,
        None,
        "missing",
        (),
        "Official DeepSense6G Radar-aided blockage archive (`Scenario30_v2.zip` / `VABT.zip`) is absent locally and "
        "requires authenticated Sign-In on https://www.deepsense6g.net/radar-aided-blockage-prediction/.",
    )


def estimate_radar_memory_report(
    n_frames: int,
    n_windows: int,
    seq_len: int = 8,
    batch_size: int = 64,
    map_shape: tuple[int, int, int] = (3, 64, 64),
    cache_dtype: str = "float16",
) -> dict:
    """Estimate exact RAM and VRAM bytes before allocating radar feature caches and mini-batches."""
    frame_elems = int(np.prod(map_shape))
    cache_bpe = 2 if cache_dtype == "float16" else 4
    eager_windowed_bytes = int(n_windows) * int(seq_len) * frame_elems * 4
    memmap_cache_bytes = int(n_frames) * frame_elems * cache_bpe
    index_array_bytes = int(n_windows) * int(seq_len) * 8
    gpu_batch_bytes = int(batch_size) * int(seq_len) * frame_elems * 4
    return {
        "n_frames": int(n_frames),
        "n_windows": int(n_windows),
        "seq_len": int(seq_len),
        "map_shape": list(map_shape),
        "cache_dtype": cache_dtype,
        "eager_windowed_mb": round(eager_windowed_bytes / (1024 ** 2), 3),
        "memmap_cache_mb": round(memmap_cache_bytes / (1024 ** 2), 3),
        "window_index_table_mb": round(index_array_bytes / (1024 ** 2), 3),
        "gpu_batch_mb": round(gpu_batch_bytes / (1024 ** 2), 3),
    }


def _validate_binary_or_nan(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Validate strictly that values are in {0, 1} or missing; turn invalid labels (-1, 2, inf) into np.nan cleanly."""
    raw = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=np.float32)
    invalid_mask = np.isfinite(raw) & ~np.isin(raw, [0.0, 1.0])
    n_invalid = int(invalid_mask.sum())
    cleaned = raw.copy()
    cleaned[invalid_mask] = np.nan
    return cleaned, n_invalid


def compute_causal_future_horizons(
    blocked_series: np.ndarray,
    seq_ids: np.ndarray | None = None,
    horizons: tuple[int, ...] = RADAR_BLOCKAGE_HORIZONS,
) -> tuple[np.ndarray, int]:
    """Compute strictly causal Future-H blockage labels `any(b[t+1 : t+1+H] == 1)` within each contiguous sequence.

    Never applies invalid labels (-1) as negative zeros; returns `(y, invalid_label_count)`.
    """
    b, n_invalid = _validate_binary_or_nan(np.asarray(blocked_series))
    n = len(b)
    if seq_ids is None:
        seq_ids = np.zeros(n, dtype=np.int64)
    else:
        seq_ids = np.asarray(seq_ids)
    y = np.full((n, len(horizons)), np.nan, dtype=np.float32)
    for sid in np.unique(seq_ids):
        idx = np.flatnonzero(seq_ids == sid)
        bs = b[idx]
        m = len(bs)
        for col_i, h in enumerate(horizons):
            for k in range(m):
                if k + h >= m:
                    continue
                fut = bs[k + 1 : k + 1 + h]
                if not np.isnan(fut).any():
                    y[idx[k], col_i] = 1.0 if np.any(fut >= 0.5) else 0.0
    return y, n_invalid


def compute_pos_weight(y_train: np.ndarray, max_weight: float = 20.0) -> np.ndarray:
    """Compute per-horizon BCE `pos_weight = neg/pos` safely from the training split only."""
    y = np.asarray(y_train, dtype=np.float32)
    pw = []
    for h in range(y.shape[1]):
        m = ~np.isnan(y[:, h])
        n_valid = int(m.sum())
        if n_valid == 0:
            pw.append(1.0)
            continue
        pos = float((y[m, h] >= 0.5).sum())
        neg = float(n_valid - pos)
        if pos <= 0.0 or neg <= 0.0:
            pw.append(1.0)
        else:
            pw.append(float(np.clip(neg / pos, 1.0, max_weight)))
    return np.asarray(pw, dtype=np.float32)


def _load_radar_mat_array(mat_path: Path) -> np.ndarray:
    mat = scipy.io.loadmat(mat_path)
    data_keys = [k for k in mat.keys() if not k.startswith("__")]
    if not data_keys:
        raise ValueError(f"No data variable found inside {mat_path}")
    arr = np.asarray(mat["data"] if "data" in mat else mat[data_keys[0]])
    if arr.dtype == object:
        arr = np.stack([np.asarray(x) for x in arr.ravel()], axis=0)
    if arr.ndim == 3:
        arr = arr[None, ...]
    return arr


def _radar_3ch_tensor(iq_frame: np.ndarray) -> np.ndarray:
    """Stack Range-Doppler log-power, CA-CFAR log-SNR, and Angle-Doppler beamforming maps -> (3, 64, 64)."""
    out = extract_radar_features_and_map(iq_frame, out_map_hw=(64, 64))
    return np.concatenate([out["rd_map"], out["ad_map"]], axis=0).astype(np.float32)


def _parse_scenario_id(path: Path, fallback_idx: int) -> int:
    m = re.search(r"(\d+)", path.name)
    return int(m.group(1)) if m else int(1000 + fallback_idx)


def _parse_official_future_columns(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Parse documented `blockage_1..blockage_10` columns directly without applying a second future shift."""
    cols_map: dict[int, np.ndarray] = {}
    total_invalid = 0
    for k in range(1, 11):
        cname = f"blockage_{k}"
        if cname in df.columns:
            cleaned, n_inv = _validate_binary_or_nan(df[cname].to_numpy())
            cols_map[k] = cleaned
            total_invalid += n_inv
    if 1 not in cols_map:
        raise ValueError("Missing required official `blockage_1` column")

    n = len(df)
    y = np.full((n, 3), np.nan, dtype=np.float32)
    y[:, 0] = cols_map[1]

    if all(k in cols_map for k in range(1, 6)):
        block5 = np.stack([cols_map[k] for k in range(1, 6)], axis=1)
        valid5 = ~np.isnan(block5).any(axis=1)
        y[valid5, 1] = (block5[valid5].max(axis=1) >= 0.5).astype(np.float32)
    elif 5 in cols_map:
        y[:, 1] = cols_map[5]

    if all(k in cols_map for k in range(1, 11)):
        block10 = np.stack([cols_map[k] for k in range(1, 11)], axis=1)
        valid10 = ~np.isnan(block10).any(axis=1)
        y[valid10, 2] = (block10[valid10].max(axis=1) >= 0.5).astype(np.float32)
    elif 10 in cols_map:
        y[:, 2] = cols_map[10]

    return y, total_invalid


def load_vabt_dataset(
    dataset_root: str | Path,
    seq_len: int = 8,
    cache_dir: str | Path | None = None,
    cache_dtype: str = "float16",
) -> dict:
    """Load ALL scenario directories under `dataset_root` into a memory-mapped per-frame cache + validated window indices.

    Never merges frames across scenarios or sequences, validates 1-based `x_1..x_T` alignment strictly, and separates
    future-labeled `blockage_1..blockage_10` ingestion from raw current-frame `blockage` causal label generation.
    """
    disc = discover_radar_blockage_dataset([dataset_root])
    if not disc.available or not disc.scenario_dirs:
        raise FileNotFoundError(f"No valid VABT/Scenario30 directories found inside {dataset_root}")

    if cache_dir is None:
        cache_dir = Path(dataset_root) / "_radar_cache"
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    mem_file = cache_path / "radar_frames_3ch.dat"

    # Pass 1: Read CSVs + inspect radar arrays per scenario, verify alignment & count total valid frames/windows
    per_scenario_stats = []
    loaded_scenarios = []
    seen_sids: set[int] = set()
    total_raw_frames = 0
    total_windows = 0

    for s_idx, s_dir_str in enumerate(disc.scenario_dirs):
        root = Path(s_dir_str)
        sid = _parse_scenario_id(root, s_idx)
        while sid in seen_sids:
            sid += 100
        seen_sids.add(sid)

        if (root / "blockage_status.csv").exists() and (root / "Radar" / "radar_data.mat").exists():
            df = pd.read_csv(root / "blockage_status.csv")
            iq_all = _load_radar_mat_array(root / "Radar" / "radar_data.mat")
            n_iq = len(iq_all)
            seq_ids = (
                pd.to_numeric(df["seq_index"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
                if "seq_index" in df.columns
                else np.ones(len(df), dtype=np.int64)
            )
            x_cols = sorted([c for c in df.columns if re.fullmatch(r"x_\d+", c)], key=lambda c: int(c.split("_")[1]))

            if x_cols and "blockage_1" in df.columns:
                if len(x_cols) < seq_len:
                    raise ValueError(f"{root}: expected >= {seq_len} x_i columns, got {len(x_cols)}")
                use_x_cols = x_cols[-seq_len:]
                raw_x = df[use_x_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                Y_raw, n_invalid_lbl = _parse_official_future_columns(df)

                # Validate one-to-one index integrity: integer, 1 <= x <= n_iq, strictly increasing, no duplicates
                valid_x = np.all(np.isfinite(raw_x), axis=1) & np.all(raw_x == np.floor(raw_x), axis=1)
                int_x = np.where(valid_x[:, None], raw_x, 0).astype(np.int64)
                in_range = np.all((int_x >= 1) & (int_x <= n_iq), axis=1)
                strictly_inc = np.all(np.diff(int_x, axis=1) > 0, axis=1) if seq_len > 1 else np.ones(len(df), dtype=bool)
                has_lbl = ~np.isnan(Y_raw).all(axis=1)

                rej_oor = int((~(valid_x & in_range)).sum())
                rej_dup = int((valid_x & in_range & ~strictly_inc).sum())
                keep_mask = valid_x & in_range & strictly_inc & has_lbl

                kept_local_idx = int_x[keep_mask] - 1  # 0-based into iq_all
                kept_y = Y_raw[keep_mask]
                kept_seqs = seq_ids[keep_mask]
                kept_row_idx = np.flatnonzero(keep_mask).astype(np.int64)
                layout_kind = "official_future_x_series"
            else:
                if n_iq != len(df):
                    raise ValueError(f"{root}: Sample count mismatch between Radar frames ({n_iq}) and CSV rows ({len(df)})")
                label_col = "blockage" if "blockage" in df.columns else [c for c in df.columns if "block" in c.lower()][0]
                y_fut, n_invalid_lbl = compute_causal_future_horizons(df[label_col].to_numpy(), seq_ids=seq_ids, horizons=RADAR_BLOCKAGE_HORIZONS)
                win_list, y_list, sq_list, r_list = [], [], [], []
                for sq in np.unique(seq_ids):
                    idx = np.flatnonzero(seq_ids == sq)
                    if len(idx) <= seq_len:
                        continue
                    for end in range(seq_len - 1, len(idx)):
                        if np.isnan(y_fut[idx[end]]).all():
                            continue
                        win_list.append(idx[end - seq_len + 1 : end + 1])
                        y_list.append(y_fut[idx[end]])
                        sq_list.append(sq)
                        r_list.append(idx[end])
                kept_local_idx = np.asarray(win_list, dtype=np.int64) if win_list else np.empty((0, seq_len), dtype=np.int64)
                kept_y = np.asarray(y_list, dtype=np.float32) if y_list else np.empty((0, 3), dtype=np.float32)
                kept_seqs = np.asarray(sq_list, dtype=np.int64)
                kept_row_idx = np.asarray(r_list, dtype=np.int64)
                rej_oor, rej_dup = 0, 0
                layout_kind = "raw_current_blockage"

        elif (root / "scenario30_single_full.csv").exists():
            df = pd.read_csv(root / "scenario30_single_full.csv")
            radar_col = "unit1_radar_1" if "unit1_radar_1" in df.columns else [c for c in df.columns if "radar" in c.lower()][0]
            label_col = "blockage_1" if "blockage_1" in df.columns else [c for c in df.columns if "block" in c.lower()][0]
            iq_all = np.stack([np.squeeze(_load_radar_mat_array(root / str(rel).lstrip("./")), axis=0) for rel in df[radar_col]], axis=0)
            n_iq = len(iq_all)
            seq_ids = (
                pd.to_numeric(df["seq_index"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
                if "seq_index" in df.columns
                else np.ones(len(df), dtype=np.int64)
            )
            y_fut, n_invalid_lbl = compute_causal_future_horizons(df[label_col].to_numpy(), seq_ids=seq_ids, horizons=RADAR_BLOCKAGE_HORIZONS)
            win_list, y_list, sq_list, r_list = [], [], [], []
            for sq in np.unique(seq_ids):
                idx = np.flatnonzero(seq_ids == sq)
                if len(idx) <= seq_len:
                    continue
                for end in range(seq_len - 1, len(idx)):
                    if np.isnan(y_fut[idx[end]]).all():
                        continue
                    win_list.append(idx[end - seq_len + 1 : end + 1])
                    y_list.append(y_fut[idx[end]])
                    sq_list.append(sq)
                    r_list.append(idx[end])
            kept_local_idx = np.asarray(win_list, dtype=np.int64) if win_list else np.empty((0, seq_len), dtype=np.int64)
            kept_y = np.asarray(y_list, dtype=np.float32) if y_list else np.empty((0, 3), dtype=np.float32)
            kept_seqs = np.asarray(sq_list, dtype=np.int64)
            kept_row_idx = np.asarray(r_list, dtype=np.int64)
            rej_oor, rej_dup = 0, 0
            layout_kind = "scenario30_single_full_csv"
        else:
            continue

        pos_counts = {
            hcol: int(np.nansum(kept_y[:, hi] >= 0.5)) if len(kept_y) else 0
            for hi, hcol in enumerate(RADAR_BLOCKAGE_COLS)
        }
        per_scenario_stats.append({
            "scenario_id": int(sid),
            "path": str(root),
            "layout": layout_kind,
            "raw_radar_frames": int(n_iq),
            "csv_rows": int(len(df)),
            "accepted_windows": int(len(kept_local_idx)),
            "rejected_out_of_range_or_nan_x": rej_oor,
            "rejected_duplicate_or_noninc_x": rej_dup,
            "invalid_label_entries": int(n_invalid_lbl),
            "horizon_pos_counts": pos_counts,
        })
        loaded_scenarios.append((sid, iq_all, kept_local_idx, kept_y, kept_seqs, kept_row_idx, total_raw_frames))
        total_raw_frames += n_iq
        total_windows += len(kept_local_idx)

    if total_windows == 0:
        raise ValueError("Zero valid supervised Radar blockage windows after alignment & validation")

    mem_est = estimate_radar_memory_report(total_raw_frames, total_windows, seq_len=seq_len, cache_dtype=cache_dtype)
    np_dt = np.float16 if cache_dtype == "float16" else np.float32
    frame_cache = np.memmap(mem_file, dtype=np_dt, mode="w+", shape=(total_raw_frames, 3, 64, 64))

    win_global_parts, y_parts, sid_parts, seq_parts, row_parts, local_end_parts = [], [], [], [], [], []
    for sid, iq_all, loc_idx, yy, sqs, rows, frame_offset in loaded_scenarios:
        for i in range(len(iq_all)):
            frame_cache[frame_offset + i] = _radar_3ch_tensor(iq_all[i]).astype(np_dt)
        if len(loc_idx):
            win_global_parts.append(loc_idx + frame_offset)
            y_parts.append(yy)
            sid_parts.append(np.full(len(loc_idx), sid, dtype=np.int64))
            seq_parts.append(sqs)
            row_parts.append(rows)
            local_end_parts.append(loc_idx[:, -1])
    frame_cache.flush()

    return {
        "frame_cache_path": str(mem_file),
        "cache_dtype": cache_dtype,
        "cache_shape": (int(total_raw_frames), 3, 64, 64),
        "window_indices": np.concatenate(win_global_parts, axis=0),
        "y": np.concatenate(y_parts, axis=0),
        "scenario_ids": np.concatenate(sid_parts, axis=0),
        "seq_ids": np.concatenate(seq_parts, axis=0),
        "csv_row_ids": np.concatenate(row_parts, axis=0),
        "local_end_frame_ids": np.concatenate(local_end_parts, axis=0),
        "per_scenario_stats": per_scenario_stats,
        "memory_estimate": mem_est,
    }


def load_vabt_scenario_dir(scenario_dir: str | Path, seq_len: int = 8) -> dict:
    """Backward-compatible wrapper returning materialized `X` for small test callers via `load_vabt_dataset`."""
    ds = load_vabt_dataset(scenario_dir, seq_len=seq_len, cache_dtype="float32")
    mm = np.memmap(ds["frame_cache_path"], dtype=np.float32, mode="r", shape=ds["cache_shape"])
    X = np.asarray(mm[ds["window_indices"]], dtype=np.float32)
    del mm
    return {"X": X, "y": ds["y"], "seq_ids": ds["seq_ids"], "scenario_ids": ds["scenario_ids"], **ds}


class RadarWindowDataset(Dataset):
    """Memory-safe lazy Dataset reading `(seq_len, 3, 64, 64)` windows from an on-disk memmap cache."""

    def __init__(self, frame_cache_path: str | Path, cache_shape: tuple[int, ...], cache_dtype: str, window_indices: np.ndarray, y: np.ndarray):
        self.frame_cache_path = str(frame_cache_path)
        self.cache_shape = tuple(cache_shape)
        self.np_dtype = np.float16 if cache_dtype == "float16" else np.float32
        self._mm = np.memmap(self.frame_cache_path, dtype=self.np_dtype, mode="r", shape=self.cache_shape)
        self.window_indices = np.asarray(window_indices, dtype=np.int64)
        self.y = np.asarray(y, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.window_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = np.asarray(self._mm[self.window_indices[idx]], dtype=np.float32)
        return torch.from_numpy(w), torch.from_numpy(self.y[idx])


def build_radar_splits_and_manifest(
    ds: dict,
    horizon_max: int = 10,
    seed: int = 42,
) -> dict:
    """Create leakage-free train/val/test boolean masks & an explicit split manifest.

    Rules:
    1. If >= 3 distinct scenarios exist: strictly scenario-separated split (sorted deterministically; 70/15/15 counts).
    2. Else if >= 5 distinct `(scenario_id, seq_index)` recordings exist: strictly sequence-separated split.
    3. Else (single chronological sequence): purge `>= horizon_max` (and `>= seq_len`) samples BOTH before and after every split cut so no input window or `Future-10` target interval crosses split boundaries!
    """
    win_idx = ds["window_indices"]
    sids = ds["scenario_ids"]
    seqs = ds["seq_ids"]
    rows = ds["csv_row_ids"]
    n = len(win_idx)
    seq_len = win_idx.shape[1]
    purge_gap = max(int(horizon_max), int(seq_len))

    uniq_scens = sorted(np.unique(sids).tolist())
    pairs = np.array([(int(sids[i]), int(seqs[i])) for i in range(n)])
    uniq_pair_tuples = sorted({(int(a), int(b)) for a, b in pairs})

    tr_m = np.zeros(n, dtype=bool)
    va_m = np.zeros(n, dtype=bool)
    te_m = np.zeros(n, dtype=bool)

    if len(uniq_scens) >= 3:
        strategy = "scenario_separated"
        n_sc = len(uniq_scens)
        n_te = max(1, round(0.20 * n_sc))
        n_va = max(1, round(0.15 * n_sc))
        if n_te + n_va >= n_sc:
            n_te, n_va = 1, 1
        tr_sc = set(uniq_scens[: n_sc - n_va - n_te])
        va_sc = set(uniq_scens[n_sc - n_va - n_te : n_sc - n_te])
        te_sc = set(uniq_scens[n_sc - n_te :])
        tr_m = np.isin(sids, list(tr_sc))
        va_m = np.isin(sids, list(va_sc))
        te_m = np.isin(sids, list(te_sc))
    elif len(uniq_pair_tuples) >= 5:
        strategy = "sequence_separated"
        m_p = len(uniq_pair_tuples)
        n_te = max(1, int(0.15 * m_p))
        n_va = max(1, int(0.15 * m_p))
        tr_p = set(uniq_pair_tuples[: m_p - n_va - n_te])
        va_p = set(uniq_pair_tuples[m_p - n_va - n_te : m_p - n_te])
        te_p = set(uniq_pair_tuples[m_p - n_te :])
        for i in range(n):
            key = (int(sids[i]), int(seqs[i]))
            if key in tr_p:
                tr_m[i] = True
            elif key in va_p:
                va_m[i] = True
            else:
                te_m[i] = True
    else:
        strategy = "chronological_purged_gap"
        b1 = int(0.70 * n)
        b2 = int(0.85 * n)
        # Purge BOTH `purge_gap` samples BEFORE boundary (protecting Future-10 label horizon)
        # AND `purge_gap` samples AFTER boundary (protecting next split's input window).
        tr_end = max(1, b1 - purge_gap)
        va_start = b1 + purge_gap
        va_end = max(va_start + 1, b2 - purge_gap)
        te_start = b2 + purge_gap
        if tr_end <= 0 or va_start >= va_end or te_start >= n:
            raise ValueError(
                f"Chronological sequence too short (n={n}) for strict pre/post purge_gap={purge_gap}"
            )
        tr_m[:tr_end] = True
        va_m[va_start:va_end] = True
        te_m[te_start:] = True

    def _split_info(mask: np.ndarray) -> dict:
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return {"count": 0, "scenario_ids": [], "seq_ids": [], "sample_idx_range": None, "frame_idx_range": None}
        w_sub = win_idx[idx]
        return {
            "count": int(len(idx)),
            "scenario_ids": sorted(np.unique(sids[idx]).tolist()),
            "seq_ids": sorted(np.unique(seqs[idx]).tolist()),
            "sample_idx_range": [int(idx.min()), int(idx.max())],
            "csv_row_range": [int(rows[idx].min()), int(rows[idx].max())],
            "frame_idx_range": [int(w_sub.min()), int(w_sub.max())],
            "sample_indices": idx.tolist() if len(idx) <= 500 else idx[:50].tolist() + ["..."] + idx[-50:].tolist(),
        }

    # Verify zero input/target overlap between splits programmatically
    tr_frames = set(win_idx[tr_m].ravel().tolist())
    va_frames = set(win_idx[va_m].ravel().tolist())
    te_frames = set(win_idx[te_m].ravel().tolist())
    input_overlap = {
        "train_val": len(tr_frames & va_frames),
        "train_test": len(tr_frames & te_frames),
        "val_test": len(va_frames & te_frames),
    }

    # Check Future-10 target spans [x_end + 1 .. x_end + horizon_max] within same scenario/seq never hit val/test
    def _future_frames(mask: np.ndarray) -> set[int]:
        out: set[int] = set()
        for i in np.flatnonzero(mask):
            end_f = int(win_idx[i, -1])
            for h in range(1, horizon_max + 1):
                out.add(end_f + h)
        return out

    if strategy == "chronological_purged_gap":
        tr_fut = _future_frames(tr_m)
        va_fut = _future_frames(va_m)
        target_overlap = {
            "train_future_vs_val_inputs": len(tr_fut & va_frames),
            "train_future_vs_test_inputs": len(tr_fut & te_frames),
            "val_future_vs_test_inputs": len(va_fut & te_frames),
        }
    else:
        target_overlap = {
            "train_future_vs_val_inputs": 0,  # disjoint scenarios or disjoint sequences
            "train_future_vs_test_inputs": 0,
            "val_future_vs_test_inputs": 0,
        }

    manifest = {
        "strategy": strategy,
        "purge_gap_samples": int(purge_gap),
        "horizon_max": int(horizon_max),
        "seq_len": int(seq_len),
        "seed": int(seed),
        "total_windows": int(n),
        "purged_boundary_samples": int(n - int(tr_m.sum() + va_m.sum() + te_m.sum())),
        "splits": {"train": _split_info(tr_m), "val": _split_info(va_m), "test": _split_info(te_m)},
        "leakage_checks": {
            "input_frame_overlap": input_overlap,
            "future_target_overlap": target_overlap,
            "zero_leakage_verified": all(v == 0 for v in input_overlap.values()) and all(v == 0 for v in target_overlap.values()),
        },
    }
    return {"train_mask": tr_m, "val_mask": va_m, "test_mask": te_m, "manifest": manifest}


def build_radar_blockage_models(in_channels: int = 3, embed_dim: int = 96, n_horizons: int = 3) -> dict[str, torch.nn.Module]:
    """Instantiate Radar CNN, Radar TCN, and Radar Transformer temporal models for Future-1/5/10 prediction."""
    return {
        "radar_cnn_gru": SensorTemporalPredictor(Radar2DCNNEncoder(in_channels, embed_dim), embed_dim, n_horizons, "cnn_gru"),
        "radar_cnn_tcn": SensorTemporalPredictor(Radar2DCNNEncoder(in_channels, embed_dim), embed_dim, n_horizons, "tcn"),
        "radar_transformer": SensorTemporalPredictor(RadarTransformerEncoder(in_channels, embed_dim, patch=8, heads=4), embed_dim, n_horizons, "tf_enc"),
    }
