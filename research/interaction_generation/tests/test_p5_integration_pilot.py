import unittest
from types import SimpleNamespace

import numpy as np

from interaction_generation.boundary_funnel import BoundaryDecision, under_space
from interaction_generation.p5_integration_pilot import _same_input, panel


class IntegrationPilotTests(unittest.TestCase):
    def test_reuse_requires_same_constraints_and_solver_variables(self):
        edges = [{'body_part': 'pelvis', 'surface': 'seat', 'role': 'support'}]
        case = SimpleNamespace(contacts=edges)
        decision = BoundaryDecision(True, (), (dict(edges[0], tier='mandatory_core'),), (), (), (), 1., {})
        self.assertTrue(_same_input(case, decision))
        moved = BoundaryDecision(True, (), decision.contacts, (), (), (3, 6), .35, {})
        self.assertFalse(_same_input(case, moved))
        self.assertFalse(_same_input(SimpleNamespace(contacts=[]), decision))

    def test_exact_union_can_contain_without_an_exit(self):
        lo, hi = np.array([-.2, -.2, .05]), np.array([.2, .2, .35])
        dims = ('top', (-1., -1., .4), (1., 1., .45))
        open_table = panel(*dims)
        closed_table = panel(*dims, enclosed=True)
        self.assertTrue(under_space(open_table, 'top', lo, hi, .4)['open_sides'])
        result = under_space(closed_table, 'top', lo, hi, .4)
        self.assertAlmostEqual(result['contained_fraction'], 1.)
        self.assertFalse(result['open_sides'])
