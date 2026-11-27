import unittest

import numpy as np

from interaction_generation.solver import SolverConfig, geometric_distinct, resolve_observation
from interaction_generation.solver_core import natural_residual, segment_distance, separating_directions


class SolverContracts(unittest.TestCase):
    def test_distance_detects_crossing_and_endpoint(self):
        a = np.array([[0.,0.,0.]])
        b = np.array([[1.,0.,0.]])
        np.testing.assert_allclose(segment_distance(a,b,a+[.5,-1,0],a+[.5,1,0]), 0.)
        np.testing.assert_allclose(segment_distance(a,b,a+[2,1,0],a+[2,2,0]), np.sqrt(2))

    def test_observation_retains_alternative_and_ignores_unknown(self):
        row = dict(body_parts=["left_palm","right_palm"], surface_candidates=["work"],
                   role="support", visibility="ambiguous")
        unknown = dict(body_parts=["right_sole"],surface_candidates=[],role="unknown",visibility="occluded")
        options, reasons = resolve_observation([row,unknown], {"work":["top"]}, {"top"})
        self.assertEqual(reasons, [])
        self.assertEqual(options, [[("left_palm","top","support")],[("right_palm","top","support")]])

    def test_solver_caps_starts(self):
        with self.assertRaises(ValueError):
            SolverConfig(max_starts=9)

    def test_body_surface_requires_opt_in_and_nonbearing_palm(self):
        edge = dict(body_parts=["left_palm"],surface_candidates=["right_thigh"],role="touch",visibility="visible")
        self.assertFalse(resolve_observation([edge],{},set())[0])
        self.assertEqual(resolve_observation([edge],{},set(),allow_thigh_touch=True),
                         ([[("left_palm","right_thigh","touch")]],[]))
        for illegal in (dict(edge,role="support"),dict(edge,body_parts=["left_sole"])):
            self.assertFalse(resolve_observation([illegal],{},set(),allow_thigh_touch=True)[0])

    def test_distinctness_does_not_use_action_name(self):
        q = np.zeros((55,3))
        t = np.zeros(3)
        self.assertFalse(geometric_distinct(q,t,q,t))
        self.assertFalse(geometric_distinct(q,t,q,t+np.array([.20,0,0])))
        rotated = q.copy()
        rotated[0,1] = .5
        self.assertTrue(geometric_distinct(q,t,rotated,t))

    def test_relaxed_arm_has_lower_soft_cost_than_horizontal_arm(self):
        joints = np.zeros((1,55,3))
        joints[0,12] = [0,0,1]
        joints[0,[16,17]] = [[-.2,0,.8],[.2,0,.8]]
        stretched = joints.copy()
        stretched[0,[18,19,20,21]] = [[-.5,0,.8],[.5,0,.8],[-.8,0,.8],[.8,0,.8]]
        relaxed = joints.copy()
        relaxed[0,[18,19,20,21]] = [[-.38,.03,.51],[.38,.03,.51],[-.46,.18,.26],[.46,.18,.26]]
        pose = np.zeros((1,55,3))
        self.assertLess(np.linalg.norm(natural_residual(pose,relaxed,set())),
                        np.linalg.norm(natural_residual(pose,stretched,set())))

    def test_sparse_triangle_separating_axis_reports_positive_gap(self):
        a = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        b = a+[0,0,.01]
        direction = separating_directions(np.array([[a,b]]))[0]
        self.assertAlmostEqual(float((b@direction).min()-(a@direction).max()),.01)
