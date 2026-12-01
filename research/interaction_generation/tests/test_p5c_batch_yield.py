import unittest
from unittest.mock import Mock

import numpy as np

from interaction_generation.p5c_proposals import ASSETS, SHAPES, macro_check, schedule
from interaction_generation.p5c_batch_yield import dispatch, summarize


class P5CBatchTest(unittest.TestCase):
    def test_schedule_is_balanced_and_reproducible(self):
        ids = set()
        for cad in ASSETS:
            for shape in SHAPES:
                plan = schedule(cad, shape)
                self.assertEqual(plan, schedule(cad, shape))
                self.assertEqual(len(plan), 32)
                self.assertEqual(len({(slot.action, slot.variant) for slot in plan}), 32)
                ids.update(slot.id for slot in plan)
        self.assertEqual(len(ids), 384)

    def test_rejected_boundary_decision_never_calls_solver(self):
        solver = Mock()
        self.assertIsNone(dispatch(False, solver))
        solver.assert_not_called()
        self.assertIs(dispatch(True, solver), solver.return_value)
        solver.assert_called_once_with()

    def test_measured_budget_and_solver_checkpoint_stop_are_distinct(self):
        rows = [dict(id='completed', accepted=True, solver_invoked=True, solver_s=31.,
                     search={'timed_out': False}, a=dict(physical=False, joint=False),
                     b=dict(physical=False, joint=False))]
        result = summarize(rows)
        self.assertEqual(result['time_caps'], 0)
        self.assertEqual(result['reached_wall_budget'], 1)

    def test_macro_check_preserves_forward_lean_and_prone_facing(self):
        joints = np.zeros((55, 3))
        joints[1], joints[2] = [-.1, 0., 0.], [.1, 0., 0.]
        joints[4], joints[5] = joints[1]+[0., 0., -.4], joints[2]+[0., 0., -.4]
        joints[7], joints[8] = joints[4]+[0., 0., -.4], joints[5]+[0., 0., -.4]

        for neck, action, expected in (
                ([0., .3, .5], 'lean_rest', True), ([0., -.3, .5], 'lean_rest', False),
                ([0., .5, 0.], 'under_prone', True), ([0., -.5, 0.], 'under_prone', False)):
            joints[12] = neck
            with self.subTest(neck=neck, action=action):
                self.assertEqual(macro_check(action, joints)[0], expected)

    def test_tracks_keep_their_own_representatives_and_merge_only_passes(self):
        joints = np.random.default_rng(42).normal(size=(55, 3))
        rows = [
            dict(id=ident, joints=joints + displacement, topology=[('pelvis', 'seat', 'support')],
                 space='on', action='sit', category_ok=True, a=dict(physical=a, joint=a),
                 b=dict(physical=b, joint=b))
            for ident, displacement, a, b in [('first', 0., True, True), ('shift', 1., True, True),
                                              ('fail', 0., False, False)]
        ]
        out = summarize(rows)
        for track in ('a', 'b'):
            self.assertEqual(out[track]['physical'], 2)
            self.assertEqual(out[track]['joint'], 2)
            self.assertEqual(out[track]['kept'], ['first'])
            self.assertEqual(out[track]['representative'], {'first': 'first', 'shift': 'first'})
