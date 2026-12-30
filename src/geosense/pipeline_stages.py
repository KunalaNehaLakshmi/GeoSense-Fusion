"""Staged, resumable, dependency-aware end-to-end run for the synthetic benchmark.

The per-sequence causal pass (render -> detect -> flow -> DeepSORT -> geometry -> radar/LiDAR/GPS -> EKFs -> LOS
probability -> features) is ONE function on purpose (strictly causal, one image pass); the ledger therefore tracks
coarse stages instead of 23 fictional ones. Changing a stage's config marks every downstream stage stale."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from .checkpointing import atomic_write_json
from .data.labels import future_event_labels
from .pipeline import GeoSensePipeline


class SyntheticPipeline(GeoSensePipeline):
    DEPENDENCIES = {"calibrate_measurements": (), "simulate_and_process": ("calibrate_measurements",), "label_audit": ("simulate_and_process",),
                    "benchmark": ("label_audit",), "final_report": ("benchmark",)}
    STAGES = tuple(DEPENDENCIES)

    def __init__(self, root="artifacts/pipeline", cache_dir="data/processed/synthetic", results_dir="results", epochs=20, seeds=(0,)):
        super().__init__(root); self.cache_dir, self.results_dir, self.epochs, self.seeds = cache_dir, results_dir, epochs, seeds
        self.functions = {"calibrate_measurements": self._calibrate, "simulate_and_process": self._simulate, "label_audit": self._audit, "benchmark": self._benchmark, "final_report": self._report}

    def _calibrate(self, cfg):
        from .experiments.dataset import get_calibration
        cm, cal, rep = get_calibration(self.cache_dir)
        return {"nees_before": rep.get("nees_before"), "nees_after": rep.get("nees_after"), "camera_class_accuracy_in_sample": rep.get("camera_class_accuracy_estimated")}

    def _simulate(self, cfg):
        from .experiments.dataset import build_all
        out = build_all(self.cache_dir, log=lambda s: None)
        return {s: {"sequences": len(v), "frames": int(sum(len(d) for d, _ in v))} for s, v in out.items()}

    def _audit(self, cfg):
        from .experiments.dataset import SPECS, ensure_sequence
        mism = 0; events = {}
        for split, specs in SPECS.items():
            events[split] = 0
            for seed, cam, w, o in specs:
                df, _ = ensure_sequence(split, seed, cam, w, o, self.cache_dir)
                ts = pd.to_datetime(df["t"], unit="s", utc=True)
                for h in (0.1, 0.5, 1.0):
                    a = np.nan_to_num(future_event_labels(ts, df["blocked"], h).to_numpy(), nan=-1); b = np.nan_to_num(df[f"y_{h:g}"].to_numpy(), nan=-1)
                    mism += int(not np.array_equal(a, b))
                events[split] += int((df["blocked"].diff() == 1).sum())
        if mism: raise RuntimeError(f"{mism} cached label columns disagree with the label function - regenerate the dataset")
        return {"label_mismatches": 0, "events_per_split": events}

    def _benchmark(self, cfg):
        from .experiments.benchmark import run
        run(self.cache_dir, self.results_dir, epochs=self.epochs, seeds=tuple(self.seeds), log=lambda s: None)
        return {"results": f"{self.results_dir}/synthetic_benchmark.json"}

    def _report(self, cfg):
        md = (Path(self.results_dir) / "SYNTHETIC_BENCHMARK.md"); return {"report": str(md), "bytes": md.stat().st_size}
