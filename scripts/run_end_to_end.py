"""Run the whole synthetic pipeline through the resumable staged runner:
simulate_and_process -> label_audit -> benchmark -> final_report.  Re-running skips completed stages whose
config is unchanged; changing a stage's config invalidates everything downstream."""
import argparse, json, sys
sys.path.insert(0, "src")
from geosense.pipeline_stages import SyntheticPipeline

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=20); p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
p.add_argument("--force", action="store_true"); p.add_argument("--stage", default=None, help="run a single stage (dependencies must be complete)")
a = p.parse_args()
pipe = SyntheticPipeline(epochs=a.epochs, seeds=tuple(a.seeds))
cfgs = {"calibrate_measurements": {"sim": "v4.1.0"}, "simulate_and_process": {"sim": "v4.1.0"}, "label_audit": {}, "benchmark": {"epochs": a.epochs, "seeds": a.seeds}, "final_report": {}}
stages = [a.stage] if a.stage else pipe.STAGES
for s in stages:
    r = pipe.run_stage(s, cfgs[s], force=a.force); print(f"{s}: {r['status']}")
print(json.dumps({k: v.get("status") for k, v in pipe.status().items()}, indent=2))
print("report: results/SYNTHETIC_BENCHMARK.md")
