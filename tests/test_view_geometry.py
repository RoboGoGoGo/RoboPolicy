import numpy as np
import pytest

from robopolicy.view_geometry import Camera, triangulate


def camera(x):
    return Camera(np.array([[400., 0, 256], [0, 400., 256], [0, 0, 1.]]),
                  np.eye(3), np.array([x, 0, 0]))


def test_two_views_recover_metric_point():
    left, right = camera(-.20), camera(.20)
    point = np.array([.08, .10, 1.3])
    result = triangulate([(c, c.project(point), 1.) for c in (left, right)])
    assert result.point == pytest.approx(point)
    assert result.reprojection_pixels < 1e-8


def test_ambiguous_and_off_ray_views_abstain():
    left, right = camera(-.20), camera(.20)
    p = np.array([0, .10, 1.])
    assert triangulate([(left, left.project(p), 1.)] * 2) is None
    assert triangulate([(left, left.project(p), 1.), (right, (200, 400), 1.)]) is None
    assert triangulate([(left, (400, 250), 1.), (right, (500, 250), 1.)]) is None
