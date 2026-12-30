# Architecture (as implemented)

```
Sensors (sim or real)                  processing/sequence.py (one causal pass per frame)
camera ─ weather ─ MOG/YOLO ─ flow ─ DeepSORT ─► camera_measurements() ──┐  ground point + covariance + metric class
radar  (range, az, Doppler) ─────────────────► polar→xy cov + Doppler ───┤
LiDAR  points ─ cluster ─────────────────────► centroid + class ─────────┤  geometry/world_tracker.py (EKF x4: cam/rad/lid/fused)
GPS 5 Hz ─ as-of join ─────────────────────► UE position → LOSLink ──────┘
                                   │
                    geometry/los.py  Monte-Carlo P(block in 0.1/0.5/1.0 s) per track → frame features per modality
power stream → causal power features        pixel boxes → black-box baseline features
                                   ▼
        models/: per-modality projector → fusion (concat | gated | masked transformer) → head (GRU | CNN-LSTM | SSM)
                 train: modality dropout, pos-weighted masked BCE, early stopping, Platt calibration, export
                                   ▼
        decision/handoff.py: threshold + cooldown → event-level outage simulation (reactive fallback, false-alarm cost)
```
Causality: nothing after frame k is used at frame k (tested for the SSM block and the causal MRF; the offline smoothers are not used in prediction).
