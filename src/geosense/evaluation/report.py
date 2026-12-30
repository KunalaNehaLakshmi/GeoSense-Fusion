from __future__ import annotations
import json
from pathlib import Path

def write_evaluation_report(metrics,output='results/final_metrics.json',metadata=None):
    p=Path(output); p.parent.mkdir(parents=True,exist_ok=True)
    payload={'metrics':metrics,'metadata':metadata or {}}
    p.write_text(json.dumps(payload,indent=2,default=str),encoding='utf-8')
    return p
