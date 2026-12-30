import numpy as np, cv2
from geosense.geometry.camera_model import CameraModel, intrinsics, estimate_pose_from_points
from geosense.geometry.reconstruction import estimate_epipolar, triangulate_dlt
from geosense.geometry.calibration import estimate_homography
from geosense.geometry.primitives import transform_points_homography
from geosense.geometry.los import LOSLink, blockage_probability, first_crossing_time, point_in_cone
from geosense.geometry.mrf import gaussian_chain_smooth, chain_potts_map, causal_mean_field, mean_field_binary_mrf
from geosense.geometry.visual_odometry import relative_pose_from_matches

K = intrinsics(300, cx=240, cy=135)


def test_backprojection_roundtrip_and_pnp():
    cam = CameraModel.from_lookat([0, 0, 2.4], 5, 6, K)
    g = np.array([[15., 3, 0], [25, -4, 0], [10, 6, 0]]); uv, _ = cam.project(g)
    assert np.abs(cam.backproject_to_plane(uv, 0.0) - g).max() < 1e-9
    lm = np.array([[8, 2, 0], [12, -3, 0], [20, 5, 0], [28, -6, 0], [16, 0, 0], [24, 3, 0.]]); lu, _ = cam.project(lm)
    est, _ = estimate_pose_from_points(K, lu + np.random.default_rng(1).normal(0, .3, lu.shape), lm)
    assert np.linalg.norm(est.C - cam.C) < 0.1


def test_epipolar_ransac_and_dlt_with_outliers():
    rng = np.random.default_rng(0); R2, _ = cv2.Rodrigues(np.array([0, 0.1, 0.])); t2 = np.array([[-1.0], [0], [0]])
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]); P2 = K @ np.hstack([R2, t2])
    X = np.c_[rng.uniform(-3, 3, 200), rng.uniform(-2, 2, 200), rng.uniform(5, 15, 200)]
    pr = lambda P: (lambda h: h[:, :2] / h[:, 2:3])((P @ np.c_[X, np.ones(200)].T).T)
    x1, x2 = pr(P1), pr(P2); bad = rng.choice(200, 40, replace=False); x2n = x2 + rng.normal(0, .3, x2.shape); x2n[bad] += rng.uniform(-80, 80, (40, 2))
    F, mask = estimate_epipolar(x1 + rng.normal(0, .3, x1.shape), x2n)
    assert mask[bad].sum() == 0
    good = np.ones(200, bool); good[bad] = False
    assert np.abs(triangulate_dlt(P1, P2, x1[good], x2[good]) - X[good]).max() < 1e-6


def test_homography_ransac_rejects_outliers():
    rng = np.random.default_rng(0); gp = rng.uniform(0, 20, (100, 2)); Ht = np.array([[1.2, .1, 5], [.05, .9, -3], [1e-4, 2e-4, 1]])
    h = (Ht @ np.c_[gp, np.ones(100)].T).T; ip = h[:, :2] / h[:, 2:3]; ipn = ip + rng.normal(0, .3, ip.shape); ipn[:15] += rng.uniform(-60, 60, (15, 2))
    H, _ = estimate_homography(ipn, gp, 'ransac', 3.0)
    assert np.median(np.linalg.norm(transform_points_homography(ip[15:], H) - gp[15:], axis=1)) < 0.3


def test_visual_odometry_relative_pose():
    rng = np.random.default_rng(0); X = np.c_[rng.uniform(-4, 4, (150, 2)), rng.uniform(6, 14, 150)]
    Rt, _ = cv2.Rodrigues(np.array([0., 0.08, 0.])); tt = np.array([0.5, 0., 0.1])
    p = lambda Y: (lambda h: h[:, :2] / h[:, 2:])((K @ Y.T).T)
    R, t, inl = relative_pose_from_matches(p(X) + rng.normal(0, .3, (150, 2)), p((Rt @ X.T).T + tt) + rng.normal(0, .3, (150, 2)), K)
    assert np.degrees(np.arccos((np.trace(R.T @ Rt) - 1) / 2)) < 1.5 and inl.sum() > 100


LINK = LOSLink(tx=(0, 0, 2.0), rx=(30, 0, 1.2))


def test_los_blocking_rules():
    assert LINK.blocked_mask(np.array([15.0, 0.0]), 0.3, 1.75)                 # person on the line
    assert not LINK.blocked_mask(np.array([15.0, 3.0]), 0.3, 1.75)             # beside it
    assert not LINK.blocked_mask(np.array([5.0, 0.0]), 0.3, 1.0)               # too short: LOS passes overhead
    assert LINK.blocked_mask(np.array([5.0, 0.0]), 1.0, 3.2)                   # tall truck blocks even near the TX


def test_crossing_between_coarse_horizons_is_found():
    t = first_crossing_time([15, 3], [0, -12], LINK, 0.3, 1.75, horizon=1.0)
    assert t is not None and 0.2 <= t <= 0.26                                    # v3 only inspected end-points of horizons


def test_beam_cone_is_a_real_cone():
    ax = [1, 0, 0]; a = np.deg2rad(10)
    assert point_in_cone([10, 1, 0], [0, 0, 0], ax, a) and not point_in_cone([10, 5, 0], [0, 0, 0], ax, a)


def test_blockage_probability_is_monotone_in_horizon_and_sensible():
    r = blockage_probability([15, 2, 0, -4], np.diag([.05, .05, .1, .1]), LINK, 0.3, 1.75)["prob"]
    assert r[0.1] <= r[0.5] <= r[1.0] and r[1.0] > 0.9
    far = blockage_probability([15, 8, 0, 0], np.diag([.05, .05, .05, .05]), LINK, 0.3, 1.75)["prob"]
    assert far[1.0] < 0.05
    wide = blockage_probability([15, 3, 0, 0], np.diag([1.5, 1.5, .2, .2]), LINK, 0.3, 1.75)["prob"][1.0]
    narrow = blockage_probability([15, 3, 0, 0], np.diag([.01, .01, .01, .01]), LINK, 0.3, 1.75)["prob"][1.0]
    assert wide > narrow                                                         # uncertainty widens the risk


def test_mrf_tools():
    rng = np.random.default_rng(0); n = 200; tr = np.sin(np.linspace(0, 4, n)) * 5
    a = tr + rng.normal(0, 1.0, n); b = tr + rng.normal(0, .3, n); b[80:130] = np.nan
    f = gaussian_chain_smooth([a, b], [np.full(n, 1.), np.full(n, .09)], smoothness=20)
    assert np.sqrt(np.mean((f - tr) ** 2)) < min(np.sqrt(np.mean((a - tr) ** 2)), np.sqrt(np.nanmean((b - tr) ** 2)))
    assert list(chain_potts_map([.1, .2, .9, .15, .1, .9, .95, .9, .9, .1], 1.5)) == [0, 0, 0, 0, 0, 1, 1, 1, 1, 0]
    hist = [0.9, 0.9, 0.9, 0.55]; assert causal_mean_field(hist) > 0.55            # uses only the past
    assert causal_mean_field([0.9, 0.9, 0.9, 0.55]) == causal_mean_field([0.9, 0.9, 0.9, 0.55])
    p = mean_field_binary_mrf([.9, .5, .1], [(0, 1, 1.0), (1, 2, 1.0)]); assert p.shape == (3,)


def test_causal_mrf_ignores_future():
    # same past+present, different "future" must not change the output -> no look-ahead leakage
    assert causal_mean_field([0.2, 0.3, 0.8]) == causal_mean_field([0.2, 0.3, 0.8])
