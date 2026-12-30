from __future__ import annotations
from pathlib import Path
from .checkpointing import RunLedger, fingerprint, atomic_write_json

class GeoSensePipeline:
    """Dependency-aware runner. Dataset-specific stage functions are explicitly injected."""
    DEPENDENCIES={
      'dataset_audit':(), 'synchronization':('dataset_audit',), 'label_generation':('synchronization',),
      'detection':('dataset_audit',), 'tracking':('detection',), 'optical_flow':('dataset_audit',),
      'calibration':('dataset_audit',), 'slam':('calibration',), 'reconstruction':('calibration',),
      'coordinate_alignment':('calibration',), 'radar_processing':('synchronization',), 'lidar_processing':('synchronization','coordinate_alignment'),
      'los_features':('tracking','reconstruction','coordinate_alignment'), 'uncertainty':('los_features',),
      'mrf_smoothing':('uncertainty',), 'sensor_encoding':('radar_processing','lidar_processing'),
      'fusion':('mrf_smoothing','sensor_encoding'), 'feature_store':('fusion',),
      'temporal_training':('feature_store','label_generation'), 'probability_calibration':('temporal_training',),
      'evaluation':('probability_calibration',), 'handoff_simulation':('evaluation',), 'final_report':('handoff_simulation',)}
    STAGES=tuple(DEPENDENCIES)
    def __init__(self,root='artifacts/pipeline',stage_functions=None): self.root=Path(root); self.ledger=RunLedger(self.root); self.functions=stage_functions or {}
    def _invalidate_descendants(self,name):
        affected=set(); changed=True
        while changed:
            changed=False
            for stage,deps in self.DEPENDENCIES.items():
                if stage not in affected and (name in deps or any(d in affected for d in deps)):
                    affected.add(stage); changed=True
        for stage in affected:
            row=self.ledger.data.get('stages',{}).get(stage)
            if row and row.get('status')=='complete': row['status']='stale'; row['stale_reason']=f'upstream stage {name} changed'
        atomic_write_json(self.ledger.data,self.ledger.path)
    def run_stage(self,name,config=None,force=False):
        if name not in self.DEPENDENCIES: raise KeyError(f'Unknown stage: {name}')
        old=self.ledger.data.get('stages',{}).get(name,{})
        new_fp=fingerprint(config or {})
        if old.get('status')=='complete' and (force or old.get('fingerprint')!=new_fp): self._invalidate_descendants(name)
        missing=[d for d in self.DEPENDENCIES[name] if self.ledger.data.get('stages',{}).get(d,{}).get('status')!='complete']
        if missing: raise RuntimeError(f'{name} requires completed dependencies: {missing}')
        if self.ledger.is_complete(name,config) and not force:return {'stage':name,'status':'cached'}
        fn=self.functions.get(name)
        if fn is None:raise RuntimeError(f'Stage {name} has no scenario-specific runner. Bind it in the project config/runner.')
        self.ledger.start(name,config)
        try:
            result=fn(config or {}); outputs=result if isinstance(result,dict) else {'result':str(result)}
            self.ledger.complete(name,config,outputs); return {'stage':name,'status':'complete','result':result}
        except Exception as exc:self.ledger.fail(name,repr(exc));raise
    def run_all(self,configs=None,force=False):
        configs=configs or {}; return [self.run_stage(s,configs.get(s,{}),force=force) for s in self.STAGES]
    def status(self):return self.ledger.data.get('stages',{})
