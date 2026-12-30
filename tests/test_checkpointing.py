import json
from pathlib import Path
from geosense.checkpointing import RunLedger, resumable_map


def test_run_ledger_config_fingerprint(tmp_path):
    ledger = RunLedger(tmp_path)
    cfg = {'model': 'tiny', 'seed': 42}
    assert not ledger.is_complete('baseline', cfg)
    ledger.start('baseline', cfg)
    ledger.complete('baseline', cfg, {'metrics': 'metrics.json'})
    assert ledger.is_complete('baseline', cfg)
    assert not ledger.is_complete('baseline', {'model': 'other', 'seed': 42})


def test_resumable_map_reuses_saved_results(tmp_path):
    calls = []
    def worker(x):
        calls.append(x)
        return {'value': x * 2}
    first = resumable_map([1, 2, 3], worker, checkpoint_dir=tmp_path, config={'threshold': .2})
    assert [r['value'] for r in first] == [2, 4, 6]
    assert calls == [1, 2, 3]
    calls.clear()
    second = resumable_map([1, 2, 3], worker, checkpoint_dir=tmp_path, config={'threshold': .2})
    assert second == first
    assert calls == []
    # Different configuration must not reuse the prior item results.
    calls.clear()
    resumable_map([1], worker, checkpoint_dir=tmp_path, config={'threshold': .9})
    assert calls == [1]
