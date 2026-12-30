"""Real DeepSense6G dataset parsing, validation, and chunked feature extraction.

Supports both extracted scenario directories (data/extracted/scenarioXX) and
direct streaming from raw ZIP archives (data/raw/scenarioXX.zip). Never fabricates
missing labels, timestamps, or absent sensor modalities.
"""
from __future__ import annotations
from dataclasses import dataclass
import io, json, math, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

from .labels import future_event_labels
from .scenario_adapter import latlon_to_local
from ..sensors.lidar import cluster_points


# Known scenario metadata discovered by Phase 2 raw ZIP inspection
BLOCKAGE_SCENARIOS = (16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29)
DUPLICATE_SCENARIOS = {22: 21}  # scenario22.zip is a duplicate of scenario21.zip
MULTIMODAL_NON_BLOCKAGE_SCENARIOS = (9, 31, 32, 33, 34)

SCENARIO_ARCHIVE_MAP = {
    16: "scenario16.zip",
    17: "scenario17.zip",
    18: "scenario18.zip",
    19: "scenario19.zip",
    20: "scenario20.zip",
    21: "scenario21.zip",
    22: "scenario22.zip",
    24: "scenario24.zip",
    25: "scenario25.zip",
    26: "scenario26.zip",
    27: "scenario27.zip",
    28: "scenario28.zip",
    29: "scenario29.zip",
    9: "scenario9_dev.zip",
    31: "scenario31_new.zip",
    32: "scenario32.zip",
    33: "scenario33.zip",
    34: "scenario34_new.zip",
}


def _norm_rel(p: str) -> str:
    return str(p).strip().replace("\\", "/").lstrip("./")


def parse_utc_timestamp_series(series: pd.Series) -> pd.Series:
    """Parse DeepSense timestamp strings like \"['23-59-00-123']\" or '01:22:30-405771' into monotonic seconds."""
    cleaned = series.astype(str).str.strip().str.strip("[]'\" ")
    # Normalize HH:MM:SS-us -> HH-MM-SS-frac
    cleaned = cleaned.str.replace(":", "-", regex=False)
    parts = cleaned.str.split("-", expand=True)
    if parts.shape[1] < 4:
        return pd.Series(np.nan, index=series.index, dtype=float)
    hh = pd.to_numeric(parts[0], errors="coerce")
    mm = pd.to_numeric(parts[1], errors="coerce")
    ss = pd.to_numeric(parts[2], errors="coerce")
    frac_str = parts[3].astype(str).str.strip()
    # Handle milliseconds (1-3 digits) vs microseconds (6 digits)
    frac_num = pd.to_numeric(frac_str, errors="coerce")
    scale = np.where(frac_str.str.len() > 3, 1e6, 1e3)
    sec = hh * 3600.0 + mm * 60.0 + ss + frac_num / scale
    # Handle UTC midnight rollover
    diffs = sec.diff()
    wraps = (diffs < -43200.0).fillna(False).cumsum() * 86400.0
    return (sec + wraps).astype(float)


def parse_blockage_value(raw_text: str) -> tuple[float, float]:
    """Return (binary_blocked_or_nan, raw_code_or_nan).
    DeepSense mappings:
      0 / 0.0 -> (0.0, 0.0)
      > 0     -> (1.0, float(val))   # includes 1 and 3xx multi-digit blockage codes in s24-29
      < 0     -> (nan, float(val))   # -1 unknown/invalid
    """
    txt = raw_text.strip()
    if not txt:
        return float("nan"), float("nan")
    try:
        val = float(txt)
    except ValueError:
        return float("nan"), float("nan")
    if not math.isfinite(val):
        return float("nan"), float("nan")
    if val == 0.0:
        return 0.0, 0.0
    if val > 0.0:
        return 1.0, val
    return float("nan"), val


def parse_power_text(raw_text: str) -> tuple[np.ndarray, int]:
    """Parse scalar or 64-beam mmWave power text into (float32 array, nan_count)."""
    tokens = raw_text.replace(",", " ").split()
    if not tokens:
        return np.empty((0,), dtype=np.float32), 0
    arr = pd.to_numeric(tokens, errors="coerce").astype(np.float32)
    n_nan = int(np.isnan(arr).sum())
    return arr, n_nan


def parse_gps_text(raw_text: str) -> tuple[float, float, bool]:
    """Parse lat/lon text file -> (lat, lon, is_valid)."""
    tokens = raw_text.replace(",", " ").split()
    if len(tokens) < 2:
        return float("nan"), float("nan"), False
    try:
        lat = float(tokens[0])
        lon = float(tokens[1])
    except ValueError:
        return float("nan"), float("nan"), False
    valid = (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
        and not (lat == 0.0 and lon == 0.0)
    )
    return lat, lon, valid


def summarize_power_vector(arr: np.ndarray) -> dict[str, float]:
    """Compute fixed-length summary features from scalar or 64-beam mmWave power."""
    if arr.size == 0 or not np.isfinite(arr).any():
        return {
            "pwr_valid": 0.0,
            "pwr_max": 0.0,
            "pwr_mean": 0.0,
            "pwr_std": 0.0,
            "pwr_min": 0.0,
            "pwr_sum": 0.0,
            "pwr_top3_mean": 0.0,
            "pwr_best_beam": 0.0,
            "pwr_entropy": 0.0,
            "pwr_n_beams": float(arr.size),
        }
    clean = np.where(np.isfinite(arr), arr, np.nan)
    valid_vals = clean[np.isfinite(clean)]
    vmax = float(np.max(valid_vals))
    vmean = float(np.mean(valid_vals))
    vstd = float(np.std(valid_vals))
    vmin = float(np.min(valid_vals))
    vsum = float(np.sum(valid_vals))
    top3 = np.sort(valid_vals)[-min(3, len(valid_vals)):]
    top3_mean = float(np.mean(top3))
    best_beam = float(np.nanargmax(clean) / max(len(arr) - 1, 1)) if len(arr) > 1 else 0.0
    pos = np.maximum(valid_vals, 0.0)
    ps = float(pos.sum())
    if ps > 1e-12 and len(pos) > 1:
        p = pos / ps
        p = p[p > 1e-12]
        ent = float(-np.sum(p * np.log(p)) / np.log(len(pos)))
    else:
        ent = 0.0
    return {
        "pwr_valid": 1.0,
        "pwr_max": vmax,
        "pwr_mean": vmean,
        "pwr_std": vstd,
        "pwr_min": vmin,
        "pwr_sum": vsum,
        "pwr_top3_mean": top3_mean,
        "pwr_best_beam": best_beam,
        "pwr_entropy": ent,
        "pwr_n_beams": float(arr.size),
    }


def summarize_2d_lidar(raw_pts: np.ndarray | None, scr_pts: np.ndarray | None) -> dict[str, float]:
    """Extract genuine features from DeepSense 2D polar LiDAR (.mat Nx2: [range_m, angle_rad])."""
    out = {
        "lid_ok": 0.0,
        "lid_n_valid": 0.0,
        "lid_min_range": 0.0,
        "lid_p10_range": 0.0,
        "lid_med_range": 0.0,
        "lid_scr_n_valid": 0.0,
        "lid_scr_min_range": 0.0,
        "lid_scr_med_range": 0.0,
        "lid_scr_angle_mean": 0.0,
        "lid_scr_angle_std": 0.0,
        "lid_scr_n_clusters": 0.0,
        "lid_scr_closest_cluster_range": 0.0,
    }
    if raw_pts is None and scr_pts is None:
        return out
    has_any = False
    if raw_pts is not None and raw_pts.ndim == 2 and raw_pts.shape[1] >= 2:
        r = raw_pts[:, 0]
        m = np.isfinite(r) & (r > 0.05)
        has_any = True
        if m.any():
            rv = r[m]
            out["lid_n_valid"] = float(m.sum()) / 460.0
            out["lid_min_range"] = float(np.min(rv))
            out["lid_p10_range"] = float(np.percentile(rv, 10))
            out["lid_med_range"] = float(np.median(rv))
    if scr_pts is not None and scr_pts.ndim == 2 and scr_pts.shape[1] >= 2:
        r = scr_pts[:, 0]
        a = scr_pts[:, 1]
        m = np.isfinite(r) & np.isfinite(a) & (r > 0.05)
        has_any = True
        if m.any():
            rv = r[m]
            av = a[m]
            out["lid_scr_n_valid"] = float(m.sum()) / 216.0
            out["lid_scr_min_range"] = float(np.min(rv))
            out["lid_scr_med_range"] = float(np.median(rv))
            out["lid_scr_angle_mean"] = float(np.mean(av))
            out["lid_scr_angle_std"] = float(np.std(av))
            # Convert polar (range, angle) -> 2D Cartesian (x, y, 0) for clustering via sensors.lidar.cluster_points
            xy = np.column_stack([rv * np.cos(av), rv * np.sin(av), np.zeros_like(rv)])
            clusters = cluster_points(xy, eps=0.8, min_points=3)
            out["lid_scr_n_clusters"] = float(min(len(clusters), 10)) / 10.0
            if clusters:
                dists = [float(np.linalg.norm(c["centroid"][:2])) for c in clusters]
                out["lid_scr_closest_cluster_range"] = float(min(dists))
    out["lid_ok"] = 1.0 if has_any else 0.0
    return out


class ScenarioSource:
    """Unified read-only interface to an extracted scenario directory OR raw ZIP archive."""

    def __init__(self, scenario_id: int, extracted_root: Path | None = None, zip_path: Path | None = None):
        self.scenario_id = int(scenario_id)
        self.extracted_root = Path(extracted_root) if extracted_root else None
        self.zip_path = Path(zip_path) if zip_path else None
        self._zf: zipfile.ZipFile | None = None
        self._zip_names: set[str] | None = None
        self.csv_prefix = ""
        self.csv_rel = ""
        self.mode = ""

        if self.extracted_root and self.extracted_root.exists():
            csvs = sorted(self.extracted_root.rglob(f"scenario{self.scenario_id}*.csv"))
            if not csvs:
                csvs = sorted(self.extracted_root.rglob("*.csv"))
            if csvs:
                self.mode = "extracted"
                self.data_root = csvs[0].parent
                self.csv_rel = csvs[0].name
                return

        if self.zip_path and self.zip_path.exists():
            self.mode = "zip"
            self._zf = zipfile.ZipFile(self.zip_path, "r")
            self._zip_names = set(self._zf.namelist())
            csvs = sorted(n for n in self._zip_names if re.search(rf"scenario{self.scenario_id}.*\.csv$", Path(n).name.lower()))
            if not csvs:
                csvs = sorted(n for n in self._zip_names if n.lower().endswith(".csv"))
            if not csvs:
                raise FileNotFoundError(f"No CSV found in {self.zip_path}")
            self.csv_rel = csvs[0]
            parent = Path(self.csv_rel).parent.as_posix()
            self.csv_prefix = "" if parent == "." else parent + "/"
            return

        raise FileNotFoundError(f"Neither extracted dir nor zip found for scenario {scenario_id}")

    def close(self):
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read_csv(self) -> pd.DataFrame:
        if self.mode == "extracted":
            df = pd.read_csv(self.data_root / self.csv_rel, low_memory=False)
        else:
            with self._zf.open(self.csv_rel) as f:
                df = pd.read_csv(f, low_memory=False)
        if "Index" in df.columns and "index" not in df.columns:
            df = df.rename(columns={"Index": "index"})
        return df

    def resolve_member(self, rel_path: str, repair_npy_to_mat: bool = True) -> tuple[str | None, bool]:
        """Return (resolved_path_key, was_repaired) or (None, False) if missing."""
        if pd.isna(rel_path):
            return None, False
        norm = _norm_rel(str(rel_path))
        if self.mode == "extracted":
            p = self.data_root / norm
            if p.is_file():
                return norm, False
            if repair_npy_to_mat and norm.endswith(".npy"):
                alt = norm[:-4] + ".mat"
                if (self.data_root / alt).is_file():
                    return alt, True
            return None, False
        else:
            full = self.csv_prefix + norm
            if full in self._zip_names:
                return full, False
            if repair_npy_to_mat and full.endswith(".npy"):
                alt = full[:-4] + ".mat"
                if alt in self._zip_names:
                    return alt, True
            return None, False

    def read_bytes(self, resolved_key: str) -> bytes:
        if self.mode == "extracted":
            return (self.data_root / resolved_key).read_bytes()
        return self._zf.read(resolved_key)

    def read_text(self, resolved_key: str) -> str:
        return self.read_bytes(resolved_key).decode("utf-8", errors="replace")


def discover_source(scenario_id: int, extracted_base: str | Path = "data/extracted", raw_base: str | Path = "data/raw") -> ScenarioSource:
    ext = Path(extracted_base) / f"scenario{scenario_id}"
    zip_name = SCENARIO_ARCHIVE_MAP.get(scenario_id, f"scenario{scenario_id}.zip")
    zp = Path(raw_base) / zip_name
    return ScenarioSource(scenario_id, extracted_root=ext if ext.exists() else None, zip_path=zp if zp.exists() else None)


def assign_contiguous_episodes(
    df: pd.DataFrame,
    scenario_id: int,
    gap_threshold_s: float = 2.0,
) -> pd.DataFrame:
    """Assign `episode_id` and `t_sec` without bridging multi-minute timestamp gaps inside a seq_index."""
    out = df.copy()
    seq_vals = out["seq_index"].to_numpy() if "seq_index" in out.columns else np.ones(len(out), dtype=int)
    if "time_stamp[UTC]" in out.columns:
        t_raw = parse_utc_timestamp_series(out["time_stamp[UTC]"]).to_numpy()
        has_ts = True
    elif "time_stamp" in out.columns:
        t_raw = parse_utc_timestamp_series(out["time_stamp"]).to_numpy()
        has_ts = True
    else:
        t_raw = np.full(len(out), np.nan)
        has_ts = False

    ep_nums = np.zeros(len(out), dtype=int)
    t_ep = np.full(len(out), np.nan, dtype=float)
    ep = 0
    for i in range(len(out)):
        if i == 0:
            ep = 0
        elif seq_vals[i] != seq_vals[i - 1]:
            ep += 1
        elif has_ts:
            dt = t_raw[i] - t_raw[i - 1]
            if not math.isfinite(dt) or dt < -1e-6 or dt > gap_threshold_s:
                ep += 1
        ep_nums[i] = ep

    out["episode_num"] = ep_nums
    out["episode_id"] = [f"s{scenario_id:02d}_seq{int(s)}_ep{int(e):03d}" for s, e in zip(seq_vals, ep_nums)]
    if has_ts:
        # Zero time per episode
        for e, idx in out.groupby("episode_num", sort=False).groups.items():
            t0 = t_raw[idx[0]]
            t_ep[idx] = t_raw[idx] - t0
    out["t_sec"] = t_ep
    out["has_timestamp"] = has_ts
    return out
