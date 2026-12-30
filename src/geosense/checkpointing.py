"""Crash-safe checkpoint and resumable-work helpers for GeoSense-Fusion.

Writes are atomic (temporary file + os.replace). Checkpoints are local artifacts;
keep them on disk and do not delete artifacts/checkpoints between sessions.
"""
from __future__ import annotations
import hashlib, json, os, tempfile, time
from pathlib import Path
from typing import Any, Callable, Iterable


def _replace_with_retry(src: str, dst: Path, retries: int = 8) -> None:
    for i in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(0.15 * (i + 1))


def atomic_write_json(data: Any, path: str | Path) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
            f.flush(); os.fsync(f.fileno())
        _replace_with_retry(tmp_name, path)
    finally:
        if os.path.exists(tmp_name): os.unlink(tmp_name)
    return path


def atomic_write_bytes(data: bytes, path: str | Path) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        _replace_with_retry(tmp_name, path)
    finally:
        if os.path.exists(tmp_name): os.unlink(tmp_name)
    return path


def fingerprint(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, default=str, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


class RunLedger:
    """Track pipeline stages; completed stages can be skipped when config matches."""
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.path = self.root / 'run_state.json'
        self.root.mkdir(parents=True, exist_ok=True)
        try: self.data = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError): self.data = {'version': 1, 'stages': {}}

    def is_complete(self, stage: str, config: Any = None) -> bool:
        row = self.data['stages'].get(stage, {})
        return row.get('status') == 'complete' and row.get('fingerprint') == fingerprint(config)

    def start(self, stage: str, config: Any = None) -> None:
        self.data['stages'][stage] = {'status': 'running', 'fingerprint': fingerprint(config),
                                      'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        atomic_write_json(self.data, self.path)

    def complete(self, stage: str, config: Any = None, outputs: Any = None) -> None:
        self.data['stages'][stage] = {'status': 'complete', 'fingerprint': fingerprint(config),
                                      'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                                      'outputs': outputs or {}}
        atomic_write_json(self.data, self.path)

    def fail(self, stage: str, error: str) -> None:
        row = self.data['stages'].setdefault(stage, {})
        row.update(status='failed', error=error, failed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        atomic_write_json(self.data, self.path)


def resumable_map(items: Iterable[Any], worker: Callable[[Any], Any], *, checkpoint_dir: str | Path,
                  key_fn: Callable[[Any], str] = lambda x: str(x), config: Any = None,
                  flush_every: int = 1) -> list[Any]:
    """Process items and persist each result, resuming completed items after interruption.

    Each item is saved independently as JSON. `worker` must return JSON-serializable data.
    Use ordered items for tracking pipelines; tracker state may require chunk-level rather
    than frame-level checkpoints and should not be parallelized blindly.
    """
    root = Path(checkpoint_dir); root.mkdir(parents=True, exist_ok=True)
    meta_path = root / 'manifest.json'
    cfg_fp = fingerprint(config)
    try: meta = json.loads(meta_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError): meta = {}
    if meta.get('config_fingerprint') != cfg_fp:
        # Do not silently reuse stale results from different model/settings.
        meta = {'config_fingerprint': cfg_fp, 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        atomic_write_json(meta, meta_path)
    results = []
    for index, item in enumerate(items):
        key = fingerprint(key_fn(item))
        result_path = root / f'{key}.json'
        if result_path.exists():
            try:
                saved = json.loads(result_path.read_text(encoding='utf-8'))
                if saved.get('_config_fingerprint') == cfg_fp:
                    results.append(saved['result']); continue
            except (OSError, json.JSONDecodeError, KeyError):
                pass
        result = worker(item)
        atomic_write_json({'key': key_fn(item), '_config_fingerprint': cfg_fp, 'result': result}, result_path)
        results.append(result)
    return results
