import unittest

import numpy as np

from interaction_generation.robust_refiner import (
    RefinementConfig,
    _bounds,
    _project_ball,
    _split_contacts,
    _triangle_gap,
)


class RobustRefinerTests(unittest.TestCase):
    def test_stage_a_keeps_bearing_hands_but_defers_touch(self):
        lower = {"body_part":"pelvis", "role":"support"}
        hand = {"body_part":"right_palm", "role":"support"}
        touch = {"body_part":"left_palm", "role":"touch"}
        self.assertEqual(_split_contacts([lower, hand, touch]), [lower, hand])

    def test_stage_b_limits_lower_limb_in_joint_norm_and_keeps_root(self):
        spec = RefinementConfig()
        joints, limits, root = _bounds("B", spec, arm_support=False)
        self.assertEqual(root, 0.)
        self.assertEqual(limits[joints.index(7)], np.deg2rad(3.))
        step = np.ones((len(joints), 3))
        clipped = _project_ball(step, limits)
        np.testing.assert_allclose(np.linalg.norm(clipped,axis=-1), limits)

    def test_triangle_gap_is_signed_and_not_a_soft_pass(self):
        first = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        second = np.array([[.2,.2,-.2],[.2,.2,.2],[.5,.2,0.]])
        axis = np.array([[0.,0.,1.]])
        self.assertAlmostEqual(_triangle_gap(first[None],second[None],axis)[0],-.2)
        second[:,2] += .4
        self.assertAlmostEqual(_triangle_gap(first[None],second[None],axis)[0],.2)
