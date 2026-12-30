"""Fast demo (~10 s): one synthetic sequence through render -> segmentation -> DeepSORT -> geometry -> EKF -> LOS probability,
then the geometric-risk handoff simulation on that sequence. No training."""
import sys
sys.path.insert(0, "src")
import numpy as np
from geosense.processing.sequence import process_sequence
from geosense.decision.handoff import HandoffConfig, simulate_handoff

df, diag = process_sequence(seed=7, camera="A", weather=0.0, max_frames=300)
print(f"{len(df)} frames, {int(((df.blocked.diff() == 1)).sum())} blockage events")
for v, name in (("cam", "camera"), ("rad", "radar"), ("lid", "lidar"), ("fus", "fused")):
    e = np.asarray(diag["gt_err"][v]); print(f"  {name:7s} median position error vs ground truth: {np.median(e):.2f} m")
risk = np.where(df["blocked"].to_numpy() == 1, 0.0, df["fus_p10"].to_numpy())
r = simulate_handoff(df["t"].to_numpy(), risk, df["blocked"].to_numpy(), HandoffConfig(risk_threshold=0.5))
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "events"})
