from pathlib import Path
import json
from geosense.pipeline import GeoSensePipeline
if __name__=='__main__':
    p=GeoSensePipeline()
    print(json.dumps(p.status(),indent=2,default=str))
    print('\nStages:', ', '.join(p.STAGES))
    print('Note: stages need scenario-specific runner bindings before run_all can execute.')
