from __future__ import annotations
import pandas as pd

def nearest_timestamp_join(reference, streams, timestamp='timestamp', tolerance='50ms'):
    """As-of align streams to reference timestamps without using future samples."""
    if timestamp not in reference: raise KeyError(timestamp)
    base=reference.copy(); base[timestamp]=pd.to_datetime(base[timestamp],utc=True,errors='raise')
    base=base.sort_values(timestamp)
    tol=pd.Timedelta(tolerance)
    for name, frame in streams.items():
        if timestamp not in frame: raise KeyError(f'{name} has no {timestamp}')
        right=frame.copy(); right[timestamp]=pd.to_datetime(right[timestamp],utc=True,errors='raise')
        right=right.sort_values(timestamp)
        base=pd.merge_asof(base,right,on=timestamp,direction='backward',tolerance=tol,suffixes=('',f'_{name}'))
        base[f'{name}__available']=base[right.columns.difference([timestamp])].notna().any(axis=1) if len(right.columns)>1 else False
    return base
