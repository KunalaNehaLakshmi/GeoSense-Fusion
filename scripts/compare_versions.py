"""Side-by-side of v0.4 (reference in docs/v0.4_reference) vs the current results for configs with the same name.
NOT apples-to-apples: v0.4.1 trains on three mountings, weather up to 0.9 and sensor outages, uses calibrated measurements,
a trained class model, health-flag availability and no raw image-quality features."""
import json, sys
import numpy as np
old = json.load(open("docs/v0.4_reference/synthetic_benchmark.json")); new = json.load(open("results/synthetic_benchmark.json"))
def ap(c, split):
    v = [r[split]["y_0.5"].get("ap") for r in c["runs"] if split in r and r[split]["y_0.5"].get("ap") is not None]
    return (np.mean(v), np.std(v), len(v)) if v else None
fmt = lambda x: "—" if x is None else f"{x[0]:.3f}" + (f" ± {x[1]:.3f}" if x[2] > 1 else "")
L = ["# v0.4 -> v0.4.1 (AP @0.5 s, mean ± std over seeds where available)", "",
     "Not apples-to-apples: see header of scripts/compare_versions.py. 'B' is a held-out mounting in both versions; 'E' and 'outages' exist only in v0.4.1.", "",
     "| Config | A v0.4 | A v0.4.1 | B v0.4 | B v0.4.1 | weather 0.9 v0.4 | weather 0.9 v0.4.1 | E v0.4.1 | outages v0.4.1 |", "|---|---|---|---|---|---|---|---|---|"]
for n, c in new["configs"].items():
    o = old["configs"].get(n)
    L.append(f"| {n} | {fmt(ap(o,'test_A')) if o else '—'} | {fmt(ap(c,'test_A'))} | {fmt(ap(o,'test_B')) if o else '—'} | {fmt(ap(c,'test_B'))} | {fmt(ap(o,'test_w09')) if o else '—'} | {fmt(ap(c,'test_w09'))} | {fmt(ap(c,'test_E'))} | {fmt(ap(c,'test_out'))} |")
open("results/DELTA_v0.4_to_v0.4.1.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
