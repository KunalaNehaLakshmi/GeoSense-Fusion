from __future__ import annotations
import argparse, json
from pathlib import Path
from geosense.data.deepsense import DeepSenseScenario

p=argparse.ArgumentParser(description='Inventory an authorized, locally downloaded DeepSense6G scenario')
p.add_argument('--root',default='data/raw')
p.add_argument('--output',default='artifacts/dataset_inventory.json')
a=p.parse_args(); ds=DeepSenseScenario(a.root); files=ds.inventory()
out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'root':str(Path(a.root).resolve()),'file_count':len(files),'files':files},indent=2),encoding='utf-8')
print(f'Inventoried {len(files)} files -> {out}')
print('This is a file inventory, not proof that all modalities or labels are present.')
