import json, numpy as np
from geosense.perception.detector import Detection
from geosense.perception.tracking import DeepSORTTracker
from geosense.perception.sequence import ResumableTrackingSequence
from geosense.geometry.world_tracker import WorldTracker


def _cross_dets(f, rng, emb=True):
    a = (10 + 3 * f, 50, 30 + 3 * f, 90); b = (200 - 3 * f, 50, 220 - 3 * f, 90)
    eA, eB = np.array([1, 0, 0.]), np.array([0, 1, 0.])
    return a, b, [Detection(tuple(np.array(a) + rng.normal(0, .7, 4)), .9, 0, eA + rng.normal(0, .05, 3) if emb else None),
                  Detection(tuple(np.array(b) + rng.normal(0, .7, 4)), .9, 0, eB + rng.normal(0, .05, 3) if emb else None)]


def test_identity_preserved_through_crossing_with_appearance():
    tr = DeepSORTTracker(min_hits=3); rng = np.random.default_rng(0); ids = {}
    for f in range(60):
        a, b, dets = _cross_dets(f, rng)
        for t in tr.update(dets):
            k = "A" if abs(t.box[0] - a[0]) < abs(t.box[0] - b[0]) else "B"; ids.setdefault(k, set()).add(t.track_id)
    assert ids == {"A": {1}, "B": {2}}


def test_kalman_coasts_through_missed_detections():
    tr = DeepSORTTracker(min_hits=1, max_age=10)
    for f in range(10): tr.update([Detection((10 + 4 * f, 50, 30 + 4 * f, 90), .9, 0)])
    for f in range(10, 13): tr.update([])                                  # occlusion
    out = tr.update([Detection((10 + 4 * 13, 50, 30 + 4 * 13, 90), .9, 0)])
    assert len(out) == 1 and out[0].track_id == 1


def test_state_roundtrip_preserves_embeddings_as_arrays():
    tr = DeepSORTTracker(min_hits=1); tr.update([Detection((0, 0, 10, 10), .9, 0, np.array([1., 0, 0]))])
    tr2 = DeepSORTTracker(); tr2.load_state_dict(json.loads(json.dumps(tr.state_dict())))
    assert isinstance(tr2.tracks[0].gallery[0], np.ndarray)               # v3 turned these into str


def test_resumable_sequence_matches_uninterrupted(tmp_path):
    rng = np.random.default_rng(1); frames = [_cross_dets(f, rng)[2] for f in range(30)]
    full = ResumableTrackingSequence(tmp_path / "a").process(list(range(30)), lambda i: frames[i])
    part = ResumableTrackingSequence(tmp_path / "b"); part.process(list(range(12)), lambda i: frames[i])
    resumed = ResumableTrackingSequence(tmp_path / "b"); rest = resumed.process(list(range(30)), lambda i: frames[i])
    assert resumed.next_index == 30 and [r[0]["track_id"] for r in rest] == [r[0]["track_id"] for r in full[12:]]


def test_world_tracker_survives_camera_outage_via_radar():
    rng = np.random.default_rng(0); wt = WorldTracker(); R = np.diag([.4, .1]); errs = []
    for k in range(100):
        t = k * .1; gt = np.array([15., -6 + 1.5 * t]); cam = [] if 30 <= k < 60 else [(1, gt + rng.normal(0, [.6, .15]), R, "pedestrian")]
        r_, az = np.hypot(*gt), np.arctan2(gt[1], gt[0]); vr = 1.5 * gt[1] / r_
        zr = np.array([r_ * np.cos(az), r_ * np.sin(az)]) + rng.normal(0, .1, 2)
        out = wt.step(t, camera=cam, radar=[(zr, np.diag([.1, .2]), vr + rng.normal(0, .05), .1, (0, 0))] if k >= 10 else [])
        if k >= 15: errs.append((k, len(wt.tracks), np.linalg.norm(out[0].x[:2] - gt)))
    e = np.array(errs); assert e[:, 1].max() == 1 and e[:, 2].mean() < 0.3          # one persistent track, accurate through the outage


def test_robust_update_downweights_gross_outliers():
    import numpy as np
    from geosense.geometry.world_tracker import WorldTracker, WorldTrack
    def run(robust):
        tr = WorldTrack(1, np.array([10.0, 0.0, 0.0, 0.0]), np.diag([0.05, 0.05, 0.1, 0.1])); R = np.diag([0.01, 0.01])
        WorldTracker._update_xy(tr, np.array([13.0, 0.0]), R, robust_thresh=9.21 if robust else None)      # 3 m gross outlier, stated sigma 0.1 m
        return tr.x[0]
    assert run(True) < run(False) and (run(True) - 10.0) < 0.5 * (run(False) - 10.0)


def test_calibration_fit_recovers_bias_and_scale():
    import numpy as np
    from geosense.processing.calibration import fit_calibration, nees_report
    rng = np.random.default_rng(0); samples = []
    for _ in range(600):
        gt = rng.uniform(5, 30, 2); R = np.diag([0.04, 0.04]); noise = rng.normal(0, [0.1, 0.1])        # stated sigma 0.2 -> actual 0.1 (overstated 4x in variance)
        samples.append({"source": "lidar", "cls": "vehicle", "z_raw": gt + noise + np.array([0.3, -0.1]), "R": R, "gt": gt})
    cal = fit_calibration(samples)
    assert np.allclose(cal.bias["lidar|vehicle"], [0.3, -0.1], atol=0.03) and 0.15 < cal.scale["lidar|vehicle"] < 0.4
    assert abs(nees_report(samples, cal)["lidar"]["median_nees"] - 1.386) < 0.3


def test_class_voter_stabilises_single_frame_errors():
    import numpy as np
    from geosense.processing.calibration import ClassVoter
    v = ClassVoter(); out = [v.vote(1, p) for p in ([.8, .1, .1], [.7, .2, .1], [.3, .6, .1], [.8, .1, .1])]
    assert out[-1] == "pedestrian" and out[2] == "pedestrian"          # one noisy frame does not flip the class
