import unittest

import numpy as np

from interaction_generation.boundary_funnel import classify, seated_vertical_reach, unreachable_ground, under_space
from interaction_generation.geometry import OriginalMesh
from test_geometry import box


class BoundaryFunnelTests(unittest.TestCase):
    def test_seat_support_and_conditional_feet(self):
        edges = [dict(body_part='pelvis', surface='seat', role='support'),
                 dict(body_part='left_sole', surface='ground', role='support'),
                 dict(body_part='right_palm', surface='armrest', role='touch')]
        self.assertEqual([e['tier'] for e in classify(edges, 'seated')],
                         ['mandatory_core', 'conditional_secondary', 'mandatory_core'])
        self.assertFalse(unreachable_ground(.55, .10, .66))
        self.assertTrue(unreachable_ground(.65, .10, .66))
        self.assertNotIn('tier', edges[0])

    def test_seated_reach_does_not_allow_thigh_to_pass_through_the_seat(self):
        leg = (.36, .33, .07)
        self.assertFalse(unreachable_ground(.58, .085, sum(leg)))
        self.assertTrue(unreachable_ground(.58, .085, seated_vertical_reach(leg)))

    def test_under_requires_space_and_route(self):
        v, f = box([-1., -1., .70], [1., 1., .80])
        top = OriginalMesh(v, f, {'top': [2, 3]})
        lo, hi = np.array([-.2, -.2, .15]), np.array([.2, .2, .65])
        row = under_space(top, 'top', lo, hi, .4)
        self.assertGreaterEqual(row['contained_fraction'], .7)
        self.assertTrue(row['open_sides'])
        beside = under_space(top, 'top', lo+[2, 0, 0], hi+[2, 0, 0], .4)
        self.assertLess(beside['contained_fraction'], .7)
        extra = [box([-1.1, -1.1, 0], [1.1, -1., .7]), box([-1.1, 1., 0], [1.1, 1.1, .7]),
                 box([-1.1, -1., 0], [-1., 1., .7]), box([1., -1., 0], [1.1, 1., .7])]
        cage = OriginalMesh(np.vstack([v]+[p for p, _ in extra]),
                            np.vstack([f]+[faces+8*i for i, (_, faces) in enumerate(extra, 1)]),
                            {'top': [2, 3]})
        self.assertFalse(under_space(cage, 'top', lo, hi, .4)['open_sides'])
