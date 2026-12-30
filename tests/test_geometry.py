import numpy as np
from geosense.geometry.primitives import point_to_segment_distance, transform_points_homography

def test_point_to_segment_distance():
    assert abs(point_to_segment_distance([1, 1], [0, 0], [2, 0]) - 1.0) < 1e-8

def test_homography_identity():
    points = np.array([[0, 0], [3, 4]], dtype=float)
    out = transform_points_homography(points, np.eye(3))
    assert np.allclose(points, out)
