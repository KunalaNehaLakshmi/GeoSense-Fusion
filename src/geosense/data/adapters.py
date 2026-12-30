"""Phase 2: Unified scenario-independent modality adapters & asynchronous sensor stream representation.

Provides clean typed adapters across all DeepSense 6G dataset families (RGB camera, mmWave power,
GPS, 2D polar LiDAR, 3D PLY LiDAR, 4-antenna complex Radar IQ, metadata/calibration, and blockage/beam
labels), plus causal asynchronous timestamp synchronization.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import io, json, math, re
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat

from .real_dataset import (
    ScenarioSource,
    assign_contiguous_episodes,
    discover_source,
    parse_blockage_value,
    parse_gps_text,
    parse_power_text,
    parse_utc_timestamp_series,
    summarize_2d_lidar,
    summarize_power_vector,
)
from .scenario_adapter import latlon_to_local


@dataclass
class StandardSampleRecord:
    scenario_id: int
    recording_id: str
    episode_id: str
    sample_id: int
    timestamp_s: float | None
    features: dict[str, Any] = field(default_factory=dict)
    availability: dict[str, float] = field(default_factory=dict)
    labels: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


def parse_ascii_ply_bytes(raw: bytes, max_points: int | None = None) -> np.ndarray:
    """Parse ASCII .ply point cloud bytes -> Nx4 float32 (x, y, z, intensity)."""
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    n_verts = 0
    header_end = -1
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("element vertex"):
            n_verts = int(s.split()[-1])
        elif s == "end_header":
            header_end = i + 1
            break
    if header_end < 0:
        raise ValueError("Malformed PLY header: missing end_header")
    body = lines[header_end : header_end + n_verts] if n_verts > 0 else lines[header_end:]
    if not body:
        return np.empty((0, 4), dtype=np.float32)
    arr = np.loadtxt(io.StringIO("\n".join(body)), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 3:
        arr = np.column_stack([arr, np.ones(len(arr), dtype=np.float32)])
    pts = arr[:, :4].astype(np.float32)
    if max_points is not None and len(pts) > max_points:
        step = max(len(pts) // max_points, 1)
        pts = pts[::step][:max_points]
    return pts


class CameraAdapter:
    """Adapter for RGB camera frames (works with extracted dirs or streaming ZIPs)."""

    def __init__(self, col_name: str = "unit1_rgb"):
        self.col_name = col_name

    def load_frame(self, src: ScenarioSource, row: pd.Series, reduced: bool = False) -> tuple[np.ndarray | None, dict[str, Any]]:
        val = row.get(self.col_name)
        key, _ = src.resolve_member(val, repair_npy_to_mat=False)
        if not key:
            return None, {"cam_ok": 0.0, "cam_key": None}
        flag = cv2.IMREAD_REDUCED_COLOR_2 if reduced else cv2.IMREAD_COLOR
        if src.mode == "extracted":
            img = cv2.imread(str(src.data_root / key), flag)
        else:
            raw = src.read_bytes(key)
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), flag)
        if img is None or img.size == 0:
            return None, {"cam_ok": 0.0, "cam_key": key, "corrupt": True}
        return img, {"cam_ok": 1.0, "cam_key": key, "height": int(img.shape[0]), "width": int(img.shape[1])}


class MmWavePowerAdapter:
    """Adapter for scalar or 64-beam mmWave power measurements."""

    def __init__(self, col_name: str = "unit1_pwr_60ghz"):
        self.col_name = col_name

    def load(self, src: ScenarioSource, row: pd.Series) -> tuple[np.ndarray, dict[str, float]]:
        val = row.get(self.col_name)
        key, _ = src.resolve_member(val, repair_npy_to_mat=False)
        if not key:
            empty = np.empty((0,), dtype=np.float32)
            return empty, summarize_power_vector(empty)
        arr, n_nan = parse_power_text(src.read_text(key))
        summ = summarize_power_vector(arr)
        summ["pwr_nan_entries"] = float(n_nan)
        return arr, summ


class GPSAdapter:
    """Adapter for unit1 (BS) and unit2 (TX/UE) GPS coordinates."""

    def __init__(self, u1_col: str = "unit1_loc", u2_col: str = "unit2_loc"):
        self.u1_col = u1_col
        self.u2_col = u2_col

    def load(self, src: ScenarioSource, row: pd.Series) -> dict[str, float]:
        u1_key, _ = src.resolve_member(row.get(self.u1_col), repair_npy_to_mat=False)
        u2_key, _ = src.resolve_member(row.get(self.u2_col), repair_npy_to_mat=False)
        if not u1_key or not u2_key:
            return {"gps_ok": 0.0, "gps_dx_m": 0.0, "gps_dy_m": 0.0, "gps_dist_m": 0.0, "u1_lat": np.nan, "u1_lon": np.nan, "u2_lat": np.nan, "u2_lon": np.nan}
        lat1, lon1, ok1 = parse_gps_text(src.read_text(u1_key))
        lat2, lon2, ok2 = parse_gps_text(src.read_text(u2_key))
        if not (ok1 and ok2):
            return {"gps_ok": 0.0, "gps_dx_m": 0.0, "gps_dy_m": 0.0, "gps_dist_m": 0.0, "u1_lat": lat1, "u1_lon": lon1, "u2_lat": lat2, "u2_lon": lon2}
        dx, dy = latlon_to_local(np.array([lat2]), np.array([lon2]), lat1, lon1, 0.0)
        dx_f, dy_f = float(dx[0]), float(dy[0])
        return {
            "gps_ok": 1.0,
            "gps_dx_m": dx_f,
            "gps_dy_m": dy_f,
            "gps_dist_m": float(math.hypot(dx_f, dy_f)),
            "u1_lat": lat1,
            "u1_lon": lon1,
            "u2_lat": lat2,
            "u2_lon": lon2,
        }


class Lidar2DAdapter:
    """Adapter for DeepSense 2D polar LiDAR (.mat) in scenarios 8, 9, 24-29."""

    def load_raw_arrays(self, src: ScenarioSource, row: pd.Series) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
        raw_pts, scr_pts = None, None
        repaired = False
        k_raw, rep = src.resolve_member(row.get("unit1_lidar"), repair_npy_to_mat=True)
        repaired = repaired or rep
        if k_raw:
            try:
                raw_pts = np.asarray(loadmat(io.BytesIO(src.read_bytes(k_raw)))["data"], dtype=np.float32)
            except Exception:
                raw_pts = None
        k_scr, _ = src.resolve_member(row.get("unit1_lidar_SCR"), repair_npy_to_mat=True)
        if k_scr:
            try:
                scr_pts = np.asarray(loadmat(io.BytesIO(src.read_bytes(k_scr)))["data"], dtype=np.float32)
            except Exception:
                scr_pts = None
        feats = summarize_2d_lidar(raw_pts, scr_pts)
        feats["lid2d_repaired"] = float(repaired)
        return raw_pts, scr_pts, feats


class Lidar3DAdapter:
    """Adapter for 3D .ply point clouds in Scenarios 31-34."""

    def load(self, src: ScenarioSource, row: pd.Series, max_points: int | None = None) -> tuple[np.ndarray | None, dict[str, float]]:
        key, _ = src.resolve_member(row.get("unit1_lidar"), repair_npy_to_mat=False)
        if not key or not key.lower().endswith(".ply"):
            return None, {"lid3d_ok": 0.0, "lid3d_n_points": 0.0}
        try:
            pts = parse_ascii_ply_bytes(src.read_bytes(key), max_points=max_points)
            return pts, {"lid3d_ok": 1.0 if len(pts) > 0 else 0.0, "lid3d_n_points": float(len(pts))}
        except Exception:
            return None, {"lid3d_ok": 0.0, "lid3d_n_points": 0.0}


class RadarIQAdapter:
    """Adapter for 4-antenna complex FMCW radar IQ (.npy in s31-34, .mat in s09)."""

    def load(self, src: ScenarioSource, row: pd.Series) -> tuple[np.ndarray | None, dict[str, Any]]:
        key, _ = src.resolve_member(row.get("unit1_radar"), repair_npy_to_mat=False)
        if not key:
            return None, {"rad_ok": 0.0}
        try:
            raw = src.read_bytes(key)
            if key.lower().endswith(".npy"):
                iq = np.load(io.BytesIO(raw))
            elif key.lower().endswith(".mat"):
                mat = loadmat(io.BytesIO(raw))
                dkey = next(k for k in mat if not k.startswith("__"))
                iq = np.asarray(mat[dkey])
            else:
                return None, {"rad_ok": 0.0}
            return iq.astype(np.complex64), {"rad_ok": 1.0, "rad_shape": list(iq.shape)}
        except Exception:
            return None, {"rad_ok": 0.0}


class BlockageLabelAdapter:
    """Adapter separating explicit blockage labels (`unit1_blockage`) from beam/power targets."""

    def parse(self, src: ScenarioSource, row: pd.Series) -> dict[str, float]:
        out = {"blocked": np.nan, "blocked_raw_code": np.nan, "label_valid": 0.0, "beam_index": np.nan, "max_pwr": np.nan}
        if "unit1_blockage" in row.index:
            key, _ = src.resolve_member(row.get("unit1_blockage"), repair_npy_to_mat=False)
            if key:
                b, code = parse_blockage_value(src.read_text(key))
                out["blocked"] = b
                out["blocked_raw_code"] = code
                out["label_valid"] = 1.0 if math.isfinite(b) else 0.0
        for col in ("unit1_beam", "unit1_beam_index"):
            if col in row.index and pd.notna(row.get(col)):
                try:
                    out["beam_index"] = float(row.get(col))
                    break
                except (TypeError, ValueError):
                    pass
        if "unit1_max_pwr" in row.index and pd.notna(row.get("unit1_max_pwr")):
            try:
                out["max_pwr"] = float(row.get("unit1_max_pwr"))
            except (TypeError, ValueError):
                pass
        return out


class MetadataCalibrationAdapter:
    """Inspect scenario metadata, sampling intervals, platform motion, and calibration presence."""

    def summarize(self, df: pd.DataFrame, scenario_id: int) -> dict[str, Any]:
        ep_df = assign_contiguous_episodes(df, scenario_id)
        t = ep_df["t_sec"].to_numpy(float)
        diffs = []
        for _, grp in ep_df.groupby("episode_id", sort=False):
            dt = np.diff(grp["t_sec"].to_numpy(float))
            dt = dt[np.isfinite(dt) & (dt > 0)]
            if len(dt):
                diffs.append(dt)
        all_dt = np.concatenate(diffs) if diffs else np.array([], float)
        return {
            "scenario_id": int(scenario_id),
            "n_rows": int(len(df)),
            "n_episodes": int(ep_df["episode_id"].nunique()),
            "has_timestamps": bool(ep_df["has_timestamp"].iloc[0]) if len(ep_df) else False,
            "dt_median_s": float(np.median(all_dt)) if len(all_dt) else None,
            "sampling_hz": float(1.0 / np.median(all_dt)) if len(all_dt) and np.median(all_dt) > 0 else None,
            "has_camera_intrinsics": False,
            "has_camera_lidar_extrinsics": False,
            "columns": list(df.columns),
        }


def align_asynchronous_streams(
    target_times_s: np.ndarray,
    streams: dict[str, tuple[np.ndarray, np.ndarray]],
    tolerance_s: float = 0.25,
) -> dict[str, dict[str, np.ndarray]]:
    """Causal backward nearest-timestamp alignment for streams at independent native rates.

    Parameters
    ----------
    target_times_s : 1-D strictly non-decreasing float timestamps (seconds).
    streams : {stream_name: (stream_times_s, values_2d)}.
    tolerance_s : maximum staleness age (s) accepted as valid.

    Returns
    -------
    {stream_name: {"values": (N, F), "valid": (N,), "age_s": (N,)}}
    """
    t_tgt = np.asarray(target_times_s, dtype=float)
    base = pd.DataFrame({"t": t_tgt, "_row": np.arange(len(t_tgt))}).sort_values("t")
    out = {}
    for name, (t_src, vals) in streams.items():
        t_s = np.asarray(t_src, dtype=float)
        v_s = np.asarray(vals, dtype=np.float32)
        if v_s.ndim == 1:
            v_s = v_s[:, None]
        if len(t_s) == 0:
            out[name] = {
                "values": np.zeros((len(t_tgt), v_s.shape[1]), dtype=np.float32),
                "valid": np.zeros(len(t_tgt), dtype=np.float32),
                "age_s": np.full(len(t_tgt), np.nan, dtype=np.float32),
            }
            continue
        sdf = pd.DataFrame(v_s, columns=[f"c{i}" for i in range(v_s.shape[1])])
        sdf["t_src"] = t_s
        sdf = sdf.sort_values("t_src")
        merged = pd.merge_asof(base[["t", "_row"]], sdf, left_on="t", right_on="t_src", direction="backward")
        merged = merged.sort_values("_row")
        age = (merged["t"] - merged["t_src"]).to_numpy(dtype=np.float32)
        ok = np.isfinite(age) & (age >= -1e-9) & (age <= float(tolerance_s))
        v_out = merged[[f"c{i}" for i in range(v_s.shape[1])]].to_numpy(dtype=np.float32, copy=True)
        v_out[~ok] = 0.0
        out[name] = {
            "values": v_out,
            "valid": ok.astype(np.float32),
            "age_s": np.where(np.isfinite(age), age, np.nan).astype(np.float32),
        }
    return out
