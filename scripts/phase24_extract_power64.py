"""Phase 24D: Extract genuine 64-beam mmWave power arrays from scenarios 17..29.

Saves float32 (N, 64) arrays aligned 1-to-1 with data/interim/real_data/scenario{sid}.pkl
under results/real_data/phase24/power64_cache/s{sid}_pwr64.npz, with strict alignment check:
nanmax(pwr64) == interim_df['pwr_max'] within 1e-4 on all valid frames.
"""
from __future__ import annotations

import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geosense.checkpointing import atomic_write_json
from geosense.data.real_dataset import SCENARIO_ARCHIVE_MAP

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "results/real_data/phase24/power64_cache"
SCENARIOS = (17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29)


def _norm_rel(p: str) -> str:
    return str(p).strip().replace("\\", "/").lstrip("./")


def _parse_64(txt: str) -> np.ndarray:
    a = np.fromstring(txt.replace(",", " "), sep=" ", dtype=np.float32)
    if a.size == 64:
        return a
    # Fallback token parse if NaN text / odd delimiters appear
    vals = []
    for tok in txt.replace(",", " ").split():
        try:
            vals.append(float(tok))
        except ValueError:
            vals.append(float("nan"))
    out = np.full(64, np.nan, dtype=np.float32)
    n = min(len(vals), 64)
    if n > 0:
        out[:n] = np.asarray(vals[:n], dtype=np.float32)
    return out


def extract_one_scenario(sid: int) -> dict:
    out_npz = CACHE_DIR / f"s{sid:02d}_pwr64.npz"
    if out_npz.exists():
        z = np.load(out_npz)
        if "pwr64" in z and "sample_index" in z:
            return {"sid": sid, "rows": int(len(z["sample_index"])), "cached": True, "max_diff": 0.0}

    t0 = time.perf_counter()
    df = pd.read_pickle(ROOT / f"data/interim/real_data/scenario{sid}.pkl")
    n = len(df)
    pwr64 = np.full((n, 64), np.nan, dtype=np.float32)

    extracted_dir = ROOT / f"data/extracted/scenario{sid}"
    zip_path = ROOT / "data/raw" / SCENARIO_ARCHIVE_MAP[sid]

    use_extracted = False
    data_root = None
    # Prefer sequential ZIP archive read when present (10x faster than opening 40k small files on NTFS)
    if (not zip_path.exists()) and extracted_dir.exists():
        csvs = sorted(extracted_dir.rglob(f"scenario{sid}*.csv")) or sorted(extracted_dir.rglob("*.csv"))
        if csvs:
            use_extracted = True
            data_root = csvs[0].parent

    if use_extracted:
        mode = "extracted"
        for i, p in enumerate(df["pwr_path"].tolist()):
            if pd.isna(p):
                continue
            fp = data_root / _norm_rel(p)
            if fp.is_file():
                pwr64[i] = _parse_64(fp.read_text(encoding="utf-8", errors="ignore"))
    else:
        mode = "zip"
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            csvs = sorted(x for x in names if x.lower().endswith(".csv"))
            par = Path(csvs[0]).parent.as_posix() if csvs else "."
            prefix = "" if par == "." else par + "/"
            for i, p in enumerate(df["pwr_path"].tolist()):
                if pd.isna(p):
                    continue
                rel = _norm_rel(p)
                key = rel if rel in names else (prefix + rel if (prefix + rel) in names else None)
                if key is not None:
                    pwr64[i] = _parse_64(zf.read(key).decode("utf-8", errors="ignore"))

    # Strict 1-to-1 alignment verification against interim pwr_max
    valid_mask = df["pwr_valid"].to_numpy(float) > 0.5
    raw_max = np.full(n, np.nan, dtype=np.float32)
    any_fin = np.isfinite(pwr64).any(axis=1)
    idx_fin = np.flatnonzero(any_fin & valid_mask)
    raw_max[idx_fin] = np.nanmax(pwr64[idx_fin], axis=1)
    ref_max = df["pwr_max"].to_numpy(np.float32)
    max_diff = float(np.nanmax(np.abs(raw_max[idx_fin] - ref_max[idx_fin]))) if len(idx_fin) else 0.0
    if max_diff > 1e-4:
        raise RuntimeError(f"Scenario {sid} pwr64 alignment mismatch! max_diff={max_diff}")

    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        sample_index=df["sample_index"].to_numpy(np.int64),
        pwr64=pwr64,
    )
    os.replace(tmp, out_npz)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "sid": sid,
        "mode": mode,
        "rows": int(n),
        "valid_rows": int(len(idx_fin)),
        "nan_beam_fraction": round(float(np.isnan(pwr64[idx_fin]).mean()), 4),
        "max_diff_vs_interim_pwrmax": round(max_diff, 8),
        "elapsed_s": elapsed,
        "cached": False,
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = []
    # Run 6 scenarios in parallel (CPU/IO bound on distinct ZIP archives)
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(extract_one_scenario, sid): sid for sid in SCENARIOS}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"[pwr64] s{res['sid']:02d}: rows={res['rows']} | diff={res.get('max_diff_vs_interim_pwrmax', 0.0)} | time={res.get('elapsed_s', 0)}s", flush=True)
    results.sort(key=lambda r: r["sid"])
    atomic_write_json(
        {"total_elapsed_s": round(time.perf_counter() - t0, 2), "scenarios": results},
        CACHE_DIR / "power64_extraction_manifest.json",
    )
    print(f"Done extracting 64-beam power for {len(results)} scenarios in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
