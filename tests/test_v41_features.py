import numpy as np, pandas as pd
from geosense.sim import scene as S
from geosense.processing.sequence import process_sequence, CAM_HEALTH_CONTRAST
from geosense.processing.calibration import metric_height
from geosense.models.trainer import build_arrays
from geosense.experiments.dataset import make_outages, SPECS, TRAIN_CAMS


def test_sensor_outage_zeroes_features_and_sets_health_flags():
    df = process_sequence(3, "A", 0.0, max_frames=130, return_diagnostics=False, outages={"radar": [(4.0, 8.0)], "camera": [(5.0, 9.0)]})
    t = df["t"].to_numpy()
    assert (df.loc[(t >= 4) & (t < 8), "rad_ok"] == 0).all() and (df.loc[(t < 4) | (t >= 8), "rad_ok"] == 1).all()
    assert (df.loc[(t >= 5) & (t < 9), "cam_ok"] == 0).all()
    rad_cols = [c for c in df.columns if c.startswith("rad_") and c != "rad_ok"]
    assert (df.loc[(t >= 4) & (t < 8), rad_cols].to_numpy() == 0).all()          # a failed sensor contributes nothing, not stale values
    assert (df.loc[(t >= 5) & (t < 9), [c for c in df.columns if c.startswith("pix_")]].to_numpy() == 0).all()


def test_camera_health_flag_does_not_encode_the_mounting():
    for cam in ("A", "B", "E"):
        clear = process_sequence(5, cam, 0.0, max_frames=40, return_diagnostics=False); fog = process_sequence(5, cam, 0.9, max_frames=40, return_diagnostics=False)
        assert clear["cam_ok"].mean() == 1.0 and fog["cam_ok"].mean() == 0.0, cam
        assert clear["diag_contrast"].min() > CAM_HEALTH_CONTRAST > fog["diag_contrast"].max()


def test_build_arrays_masks_and_zeroes_unavailable_steps():
    n = 40; df = pd.DataFrame({"seq": 1, "blocked": 0, "f": np.ones(n), "g": np.ones(n), "ok": [1.0] * 20 + [0.0] * 20,
                               "y_0.1": 0.0, "y_0.5": 0.0, "y_1": 0.0})
    d = build_arrays([df], {"a": ["f"], "b": ["g"]}, T=5, avail_cols={"a": "ok"})
    late = d["meta"][:, 1] >= 30
    assert (d["avail"][late][:, :, 0] == 0).all() and (d["x"]["a"][late] == 0).all()          # masked AND zeroed
    assert (d["avail"][:, :, 1] == 1).all() and (d["x"]["b"] == 1).all()                         # modality without a health column untouched


def test_outage_generator_is_deterministic_and_bounded():
    assert make_outages(601, "all") == make_outages(601, "all") and make_outages(601, "none") == {}
    o = make_outages(601, "all"); assert set(o) == {"camera", "radar", "lidar"}
    assert all(6.0 <= w[0][0] and w[0][1] <= 40.0 and 4.0 <= w[0][1] - w[0][0] <= 7.0 for w in o.values())


def test_metric_height_recovers_pole_height_from_camera_geometry():
    for name in ("A", "B", "E"):
        cam = S.camera_by_name(name); top, _ = cam.project(np.array([[15.0, 3.0, 1.75]])); g = np.array([15.0, 3.0])
        assert abs(metric_height(cam, g, top[0]) - 1.75) < 0.05


def test_held_out_mountings_are_not_in_training_or_calibration_set():
    from geosense.processing.calibration import CAL_RUNS
    assert {"B", "E"}.isdisjoint(TRAIN_CAMS) and {"B", "E"}.isdisjoint({c for _, c, _ in CAL_RUNS})
    assert {c for s in ("train", "val") for _, c, _, _ in SPECS[s]} <= {"A", "C", "D"}
    assert {c for _, c, _, _ in SPECS["test_B"]} == {"B"} and {c for _, c, _, _ in SPECS["test_E"]} == {"E"}
