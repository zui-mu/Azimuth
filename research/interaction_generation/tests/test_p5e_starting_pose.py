import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from interaction_generation.p5e_probe import product_failure_gates
from interaction_generation.p5e_starts import LOWER_JOINTS, hybrid_pose, verdict
from interaction_generation.solver import JointRefinement, SolverConfig, solve


class StartingPoseTests(unittest.TestCase):
    def test_hybrid_switches_leg_chain_without_rotating_world_upper_chain(self):
        q = np.random.default_rng(1103).normal(0., .15, size=(55, 3)).astype(np.float32)
        analytic = np.zeros_like(q)
        raw_t, new_t = np.zeros(3), np.array([.04, -.01, .02])
        mixed, translation = hybrid_pose((q, raw_t), (analytic, new_t))
        np.testing.assert_array_equal(mixed[list(LOWER_JOINTS)], analytic[list(LOWER_JOINTS)])
        indices = sorted(set(range(len(q))) - set(LOWER_JOINTS) - {3})
        np.testing.assert_array_equal(q[indices], mixed[indices])
        original = Rotation.from_rotvec(q[0])*Rotation.from_rotvec(q[3])
        adjusted = Rotation.from_rotvec(mixed[0])*Rotation.from_rotvec(mixed[3])
        self.assertLess((original.inv()*adjusted).magnitude(), 1.e-7)
        np.testing.assert_array_equal(translation, new_t)

    def test_opt_in_start_requires_single_explicit_start(self):
        opts = JointRefinement(seconds=30.)
        with self.assertRaises(ValueError):
            solve(None, None, None, None, {}, None, joint_refinement=opts)

    def test_dispatch_uses_explicit_backend_for_all_three_arms(self):
        q, t = np.zeros((55, 3)), np.zeros(3)
        with patch('interaction_generation.solver._solve_joint_start') as run:
            body, verifier, cad, axes = Mock(), Mock(), Mock(), np.eye(3)[:2]
            config = SolverConfig(max_starts=1, max_iterations=8)
            opts = JointRefinement(seconds=30.)
            result = solve(body, verifier, cad, None, {}, axes, config=config,
                           starting_pose=(q, t), known_contacts=[{'role': 'support'}], joint_refinement=opts)
            self.assertIs(result, run.return_value)
            self.assertIs(run.call_args.args[-1], opts)

    def test_decision_requires_cross_source_rescues_for_initialization_hypothesis(self):
        rows = [dict(source=src, raw=False, hybrid=False, curated=True,
                     distinct=dict(hybrid=True, curated=True))
                for src in ('P5B', 'P5D', 'P5D')]
        self.assertEqual(verdict(rows), 'initialization_gap')
        self.assertEqual(verdict(rows[:1]), 'inconclusive')
        rows[0]['distinct']['curated'] = False
        self.assertEqual(verdict(rows), 'inconclusive')

    def test_product_attribution_does_not_count_permitted_cad_overlap(self):
        end = dict(gates=dict(ground=True, self_intersection=False, clearance=True, naturalness=True,
                              cad=False, support=True),
                   b=dict(physical=False, support=dict(passed=False)),
                   contacts=[dict(status='pass')], overlap=dict(status='pass', patches=[]),
                   compensation=dict(passed=False))
        self.assertEqual(product_failure_gates(end, []), {'self_intersection', 'product_support', 'compensation'})
