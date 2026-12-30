from __future__ import annotations
from pathlib import Path
import hashlib, json, os, tempfile
import pandas as pd

class FeatureStore:
    """Fingerprint-keyed tabular feature cache; writes atomically and rejects stale keys."""
    def __init__(self,root='data/processed/features'): self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True)
    def _key(self,name,inputs,config):
        raw=json.dumps({'name':name,'inputs':inputs,'config':config},sort_keys=True,default=str).encode()
        return hashlib.sha256(raw).hexdigest()
    def save(self,name,frame,inputs,config):
        key=self._key(name,inputs,config); path=self.root/f'{name}-{key[:16]}.pkl'
        tmp=path.with_suffix('.pkl.tmp')
        frame.to_pickle(tmp); os.replace(tmp,path)
        path.with_suffix('.json').write_text(json.dumps({'key':key,'rows':len(frame),'columns':list(frame.columns)},indent=2),encoding='utf-8')
        return path
    def load(self,name,inputs,config):
        key=self._key(name,inputs,config); path=self.root/f'{name}-{key[:16]}.pkl'
        if not path.exists(): return None
        return pd.read_pickle(path)
