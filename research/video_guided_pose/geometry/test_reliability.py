import unittest

import numpy as np

from azimuth.geometry import look_at
from .coarse import triangulate
from .reliability import FEATURES, weights_for_views
from ..observations.keypoints import POINT_NAMES


class ReliabilityTests(unittest.TestCase):
    def test_missing_views_and_nonfinite_prediction_fall_back(self):
        cameras = [look_at(str(i), eye, (0, 0, .8)) for i, eye in
                   enumerate(((3, 2, 1), (-2, 3, 1), (-3, -2, 1), (2, -3, 1)))]
        xy = np.array([[c.project((0, 0, .8))[0]] * len(POINT_NAMES) for c in cameras])
        valid = np.ones(xy.shape[:2], dtype=bool)
        valid[2:, 0] = False
        xy[~valid] = np.nan
        original = np.full(valid.shape, .8)
        weights, trace = weights_for_views(cameras, xy, original, valid, lambda x: np.full(len(x), .5))
        np.testing.assert_array_equal(weights[:, 0], original[:, 0])
        np.testing.assert_allclose(weights[:, 1:], .4)
        self.assertEqual(trace["fallback"], 2)
        unchanged, trace = weights_for_views(cameras, xy, original, valid,
                                             lambda x: np.full((len(x),), np.nan))
        np.testing.assert_array_equal(unchanged, original)
        self.assertEqual(trace["fallback"], int(valid.sum()))
        self.assertEqual(triangulate(cameras, xy, unchanged, valid),
                         triangulate(cameras, xy, original, valid))
        self.assertIn("epipolar_min", FEATURES)
