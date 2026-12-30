"""Safe, resumable per-scenario ZIP extractor for DeepSense6G archives."""
from __future__ import annotations
import json, shutil, time, zipfile
from pathlib import Path
from ..checkpointing import atomic_write_json


def safe_extract_archive(zip_path: str | Path, dest_dir: str | Path, *, force: bool = False) -> dict:
    """Safely extract `zip_path` into `dest_dir` with path-traversal protection and manifest verification."""
    zp = Path(zip_path)
    dest = Path(dest_dir)
    manifest_path = dest / "_extraction_manifest.json"
    if not zp.exists():
        raise FileNotFoundError(zp)

    with zipfile.ZipFile(zp, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        expected_files = len(infos)
        expected_bytes = sum(i.file_size for i in infos)

        if manifest_path.exists() and not force:
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                if (
                    m.get("status") == "complete"
                    and m.get("archive_name") == zp.name
                    and m.get("archive_size") == zp.stat().st_size
                    and m.get("expected_files") == expected_files
                ):
                    return {**m, "cached": True}
            except (OSError, json.JSONDecodeError):
                pass

        dest.mkdir(parents=True, exist_ok=True)
        root = dest.resolve()
        for member in infos:
            target = (dest / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe ZIP path detected in {zp.name}: {member.filename}")

        t0 = time.perf_counter()
        errors = []
        extracted = 0
        seen_dirs: set[Path] = {dest}
        for member in infos:
            target = dest / member.filename
            if target.exists() and target.stat().st_size == member.file_size:
                extracted += 1
                continue
            parent = target.parent
            if parent not in seen_dirs:
                parent.mkdir(parents=True, exist_ok=True)
                seen_dirs.add(parent)
            try:
                with zf.open(member, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=262144)
                extracted += 1
            except Exception as exc:
                errors.append({"member": member.filename, "error": repr(exc)})

        elapsed = time.perf_counter() - t0

    manifest = {
        "archive_name": zp.name,
        "archive_size": zp.stat().st_size,
        "dest_dir": str(dest),
        "expected_files": expected_files,
        "expected_bytes": expected_bytes,
        "extracted_files": extracted,
        "errors": errors,
        "elapsed_seconds": round(elapsed, 2),
        "status": "complete" if not errors and extracted == expected_files else "incomplete",
        "cached": False,
    }
    atomic_write_json(manifest, manifest_path)
    return manifest
