import unittest

import numpy as np

from interaction_generation import p6b_runtime
from interaction_generation.p6b_slice import RUN_ARMS


class BraceClosureTests(unittest.TestCase):
    def test_clean_arm_uses_two_coupled_slots_within_the_existing_budget(self):
        self.assertEqual(p6b_runtime.candidate_names('A_clean_multi', False),
                         ('raw', 'settled', 'coupled_palm_foot', 'coupled_palm_foot_reach'))
        self.assertFalse(p6b_runtime.OFF.enabled)
        self.assertEqual(RUN_ARMS, {'A_single': 1, 'A_clean_multi': 4})

    def test_image_arm_cues_require_a_common_supported_route(self):
        from interaction_generation.p6c_seeding import image_arm_directions

        def observed(xyz, views):
            return dict(point_m=xyz, support=views)

        points = {6: observed([0, 0, 1], ['main', 'aux']),
                  8: observed([1, 0, 0], ['main', 'aux']),
                  10: observed([1, 1, 0], ['main', 'aux'])}
        upper, forearm = image_arm_directions(points)['right']
        np.testing.assert_allclose(upper, [2 ** -.5, 0., -2 ** -.5])
        np.testing.assert_allclose(forearm, [0., 1., 0.])
        points[10]['support'] = ['main', 'other']
        self.assertNotIn('right', image_arm_directions(points))

    def test_runtime_arm_order_is_based_on_observed_world_rays(self):
        from interaction_generation.p6c_seeding import image_arm_error

        joints = np.zeros((55, 3))
        joints[[17, 19, 21]] = [[1., 0., 0.], [2., 0., 0.], [2., 1., 0.]]
        self.assertAlmostEqual(image_arm_error(joints, {'right': [[1., 0., 0.], [0., 1., 0.]]}), 0.)
        self.assertAlmostEqual(image_arm_error(joints, {'right': [[1., 0., 0.], [1., 0., 0.]]}), 45.)
        self.assertIsNone(image_arm_error(joints, {}))
