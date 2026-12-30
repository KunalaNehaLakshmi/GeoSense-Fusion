"""Structural test of the real-data adapter on a scenario folder FABRICATED from the simulator
(JPEG frames + CSV). Proves the I/O + mapping logic; says nothing about real DeepSense6G accuracy."""
import numpy as np, pandas as pd, cv2
from geosense.sim import scene as S
from geosense.data.scenario_adapter import ScenarioConfig, process_scenario, latlon_to_local, blockage_from_power
from geosense.perception.classical_detector import MOGDetector
from geosense.processing.sequence import GEOM_FEATS


def _fabricate(root, n=90, seed=3):
    cfg = S.SceneConfig(); sc = S.build_scene(seed, cfg); rng = np.random.default_rng(0)
    cam = S.camera_A(); bg = S.make_background(seed); blocked, loss = S.true_blocked(sc); pw = S.rx_power(sc, loss, rng)
    (root / "img").mkdir(parents=True); rows = []
    for k in range(n):
        cv2.imwrite(str(root / "img" / f"{k:05d}.jpg"), S.render_frame(sc, k, cam, bg, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"rgb": f"img/{k:05d}.jpg", "pwr": pw[k], "ux": sc["ue_xy"][k, 0], "uy": sc["ue_xy"][k, 1]})
    pd.DataFrame(rows).to_csv(root / "scenario.csv", index=False)


def test_adapter_produces_the_pipeline_feature_table(tmp_path):
    _fabricate(tmp_path)
    cfg = ScenarioConfig(root=str(tmp_path), image_col="rgb", power_col="pwr", gps_cols=("ux", "uy"))
    df = process_scenario(cfg, MOGDetector())
    assert len(df) == 90 and {"blocked", "y_0.5", "pow_drop", "cam_p05", "fus_p10", "pix_0", "gps_ok", "cam_ok", "rad_ok", "lid_ok"} <= set(df.columns)
    assert (df[[f"rad_{f}" for f in GEOM_FEATS]].to_numpy() == 0).all()           # radar absent -> zeros (masked downstream)
    assert (df[[f"lid_{f}" for f in GEOM_FEATS]].to_numpy() == 0).all()
    assert np.isfinite(df.drop(columns=["y_0.1", "y_0.5", "y_1"]).to_numpy(float)).all()
    assert df["cam_n_trk"].max() > 0                                                # the camera path actually tracked something


def test_latlon_conversion_and_blockage_heuristic():
    x, y = latlon_to_local(33.4208, -111.9400 + 0.0001, 33.4208, -111.9400, heading_deg=0.0)   # ~9.3 m east of origin, heading north
    assert abs(x) < 0.01 and abs(abs(y) - 9.3) < 0.3
    p = np.r_[np.full(40, -60.0), np.full(10, -80.0), np.full(20, -60.0)]; b = blockage_from_power(p, 10, 30)
    assert b[:40].sum() == 0 and b[40:50].all()
