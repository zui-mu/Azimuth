import os
from pathlib import Path
import unittest

import numpy as np
import torch

from azimuth.body import load_pose
from lift_mesh import LiftMeshRefiner


class LiftMeshTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        project = Path(os.environ['AZIMUTH_PROJECT'])
        cls.refiner = LiftMeshRefiner(project)
        cls.q, cls.t = load_pose(project / 'model' / 'seated_pose.npz')

    def test_applies_both_unilateral_lifts_without_changing_upper_pose(self):
        for left, right in ((0., 0.), (.03, 0.), (0., .04), (.052, 0.), (0., .052)):
            with self.subTest(left=left, right=right):
                q, t, checks = self.refiner.refine(self.q, self.t, left_height_m=left, right_height_m=right)
                self.assertTrue(np.array_equal(np.delete(q, [1, 2, 4, 5, 7, 8, 10, 11], axis=0),
                                               np.delete(self.q, [1, 2, 4, 5, 7, 8, 10, 11], axis=0)))
                self.assertTrue(np.array_equal(t, self.t))
                geometry = checks['geometry']
                self.assertLessEqual(geometry['ground_penetration_mm'], .1)
                self.assertFalse(any(geometry['intersecting_triangles_by_component'].values()))
                self.assertFalse(geometry['components_enclosed_by_human_mesh'])
                for gap in geometry['seat_gap_mm'].values():
                    self.assertTrue(-.1 <= gap <= 5.)
                for side, target in (('left', left), ('right', right)):
                    sole = geometry['feet_gap_mm'][side]
                    self.assertLess(abs(min(sole.values()) - 1000 * target), 2.)
                    if not target:
                        self.assertLessEqual(max(sole.values()), 5.)

    def test_rejects_nonfinite_height(self):
        with self.assertRaises(ValueError):
            self.refiner.refine(self.q, self.t, left_height_m=float('nan'), right_height_m=0.)

    def test_ankle_target_controls_shin_direction_and_rejects_outliers(self):
        with torch.no_grad():
            _, joints = self.refiner.body(torch.from_numpy(self.q), torch.from_numpy(self.t), mesh=False)
        expected = joints[7].numpy() + np.array([0., .07, .03], dtype=np.float32)
        q, t, checks = self.refiner.refine(self.q, self.t, left_height_m=.03, right_height_m=0.,
                                          ankle_targets_m={'left': expected})
        self.assertEqual(checks['ankle_target_status']['left'], 'used')
        self.assertLess(checks['ankle_fit_distance_mm']['left'], 20.)
        self.assertLess(abs(checks['height_error_mm']['left']), 2.)
        self.assertLessEqual(checks['geometry']['ground_penetration_mm'], .1)
        _, _, checks = self.refiner.refine(q, t, left_height_m=.03, right_height_m=0.,
                                          ankle_targets_m={'left': expected + 1.})
        self.assertEqual(checks['ankle_target_status']['left'], 'outlier')


if __name__ == '__main__':
    unittest.main()
