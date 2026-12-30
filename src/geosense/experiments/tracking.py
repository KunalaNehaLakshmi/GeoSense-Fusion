from __future__ import annotations
import json, hashlib, time
from pathlib import Path

class ExperimentTracker:
    """Append-only JSONL experiment metadata and artifact manifest."""
    def __init__(self,root='results/experiments'):
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True); self.log=self.root/'runs.jsonl'
    def log_run(self,config,metrics,artifacts=None,tags=None):
        row={'time_unix':time.time(),'config':config,'metrics':metrics,'artifacts':artifacts or [],'tags':tags or []}
        row['run_id']=hashlib.sha256(json.dumps(row,sort_keys=True,default=str).encode()).hexdigest()[:16]
        with self.log.open('a',encoding='utf-8') as f:f.write(json.dumps(row,default=str)+'\n')
        return row['run_id']
    def read(self):
        if not self.log.exists(): return []
        return [json.loads(x) for x in self.log.read_text(encoding='utf-8').splitlines() if x.strip()]
