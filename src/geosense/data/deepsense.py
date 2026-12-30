from __future__ import annotations
from pathlib import Path
import pandas as pd

class DeepSenseScenario:
    """Conservative file inventory/loader. Dataset-specific columns must be mapped explicitly."""
    def __init__(self,root): self.root=Path(root)
    def inventory(self):
        if not self.root.exists(): raise FileNotFoundError(self.root)
        return [{'path':str(p.relative_to(self.root)),'suffix':p.suffix.lower(),'bytes':p.stat().st_size} for p in sorted(self.root.rglob('*')) if p.is_file()]
    def load_csv(self,path,**kwargs):
        p=Path(path); p=p if p.is_absolute() else self.root/p
        if not p.exists(): raise FileNotFoundError(p)
        return pd.read_csv(p,**kwargs)
    def find(self,patterns):
        out=[]
        for pat in patterns: out.extend(self.root.rglob(pat))
        return sorted(set(p for p in out if p.is_file()))
