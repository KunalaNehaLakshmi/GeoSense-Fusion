"""Reproducible experiment ledger helper (Rule 7)."""
from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

from ..checkpointing import fingerprint

LEDGER_FIELDS = [
    "id",
    "timestamp_utc",
    "code_version",
    "config_hash",
    "seed",
    "split",
    "metrics_json",
    "notes",
]


def get_code_version(repo_root: str | Path = ".") -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def append_ledger_row(
    ledger_path: str | Path,
    exp_id: str,
    config: Any,
    seed: int | str,
    split: str,
    metrics: dict,
    notes: str = "",
    repo_root: str | Path = ".",
) -> Path:
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    row = {
        "id": str(exp_id),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": get_code_version(repo_root),
        "config_hash": fingerprint(config)[:16],
        "seed": str(seed),
        "split": str(split),
        "metrics_json": json.dumps(metrics, separators=(",", ":"), sort_keys=True, default=str),
        "notes": str(notes),
    }
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)
    return path
