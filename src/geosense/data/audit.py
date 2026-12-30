from __future__ import annotations
from pathlib import Path
import pandas as pd

SUPPORTED = {".csv", ".parquet", ".json", ".jsonl", ".mat", ".p", ".pickle", ".pkl", ".zip"}

def inventory(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root.resolve()}")
    rows = []
    for p in root.rglob("*"):
        if p.is_file():
            try:
                rel = p.relative_to(root).as_posix()
            except ValueError:
                rel = str(p)
            rows.append({
                "relative_path": rel,
                "suffix": p.suffix.lower(),
                "size_bytes": p.stat().st_size,
                "supported_inspection": p.suffix.lower() in SUPPORTED,
            })
    return pd.DataFrame(rows).sort_values("relative_path").reset_index(drop=True) if rows else pd.DataFrame(
        columns=["relative_path", "suffix", "size_bytes", "supported_inspection"]
    )

def inspect_csv(path: str | Path, sample_rows: int = 5) -> dict:
    path = Path(path)
    df = pd.read_csv(path, nrows=max(sample_rows, 1000), low_memory=False)
    return {
        "path": str(path),
        "shape_sampled": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_fraction": df.isna().mean().sort_values(ascending=False).to_dict(),
        "preview": df.head(sample_rows),
    }
