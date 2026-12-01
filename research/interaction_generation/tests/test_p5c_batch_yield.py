import unittest
from unittest.mock import Mock

import numpy as np

from interaction_generation.p5c_proposals import ASSETS, SHAPES, schedule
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
