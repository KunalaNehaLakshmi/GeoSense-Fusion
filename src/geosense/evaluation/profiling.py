from __future__ import annotations
import time, tracemalloc, platform

def profile_call(fn,*args,**kwargs):
    tracemalloc.start(); t=time.perf_counter()
    try: result=fn(*args,**kwargs)
    finally:
        elapsed=time.perf_counter()-t; current,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    return result,{'latency_seconds':elapsed,'python_peak_bytes':peak,'python_current_bytes':current,'platform':platform.platform()}
