from pathlib import Path
import tempfile
import unittest

import numpy as np

from .coarse import triangulate
from .standard_views import standard_cameras, FRAME_IDS
from ..camera.track import camera_from_record
from ..observations.keypoints import POINT_NAMES, load_observations, save_observations


class StandardViewsTests(unittest.TestCase):
    def test_three_distinct_projections_and_four_view_contract(self):
        rows = standard_cameras()
        cameras = [camera_from_record(row) for row in rows]
        self.assertEqual(tuple(c.id for c in cameras), FRAME_IDS)
        np.testing.assert_allclose([c.R[2] for c in cameras],
                                   [[0, -1, 0], [1, 0, 0], [0, 0, -1]], atol=1.e-12)
        point = np.array([.15, -.13, 1.1])
        pixels = np.array([[c.project(point)[0]] * len(POINT_NAMES) for c in cameras])
        confidence = np.ones(pixels.shape[:2])
        valid = np.ones(confidence.shape, dtype=bool)
        valid[1:, 0] = False
        with tempfile.TemporaryDirectory() as temp:
            path = save_observations(Path(temp)/"inputs", rows, (pixels, confidence, valid), "analytic")
            with self.assertRaises(ValueError):
                load_observations(path)
            results = triangulate(*load_observations(path, expected_views=3))
        self.assertEqual(results[POINT_NAMES[0]]["status"], "insufficient_views")
        for name in POINT_NAMES[1:]:
            np.testing.assert_allclose(results[name]["point_m"], point, atol=1.e-9)
