from __future__ import annotations
import json
from pathlib import Path
from .tracking import DeepSORTTracker
from ..checkpointing import atomic_write_json, fingerprint


class ResumableTrackingSequence:
    """Ordered frame processor that persists tracker state after every frame, so a crash resumes
    at the next unprocessed frame with identical track IDs and Kalman state."""
    def __init__(self, checkpoint_dir, tracker=None, config=None):
        self.root = Path(checkpoint_dir); self.root.mkdir(parents=True, exist_ok=True)
        self.tracker = tracker or DeepSORTTracker(); self.config_fp = fingerprint(config or {})
        self.state_path = self.root / "tracker_state.json"; self.manifest_path = self.root / "manifest.json"
        self.next_index = 0
        if self.manifest_path.exists() and self.state_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest.get("config_fingerprint") == self.config_fp:
                self.tracker.load_state_dict(json.loads(self.state_path.read_text(encoding="utf-8")))
                self.next_index = int(manifest.get("next_index", 0))

    def process(self, frame_records, detector_fn):
        outputs = []
        for index in range(self.next_index, len(frame_records)):
            tracks = self.tracker.update(detector_fn(frame_records[index]))
            row = [{"track_id": t.track_id, "xyxy": list(t.box), "class_id": t.class_id,
                    "hits": t.hits, "missed": t.missed} for t in tracks]
            atomic_write_json(row, self.root / f"frame_{index:08d}.json")
            atomic_write_json(self.tracker.state_dict(), self.state_path)
            self.next_index = index + 1
            atomic_write_json({"config_fingerprint": self.config_fp, "next_index": self.next_index}, self.manifest_path)
            outputs.append(row)
        return outputs
