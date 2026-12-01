import unittest

import numpy as np

from azimuth.geometry import look_at
from interaction_generation.p5b_route_a import limb_pairs, primary_observations, triangulated


class RouteATests(unittest.TestCase):
    def test_two_view_consensus_and_zero_confidence_are_independent(self):
        cameras = [look_at(str(i), eye, [0, 0, 1], 640, 480, 720)
                   for i, eye in enumerate(([0, 4, 1.5], [3, 3, 1.5], [-3, 3, 1.5]))]
        p = np.array([.1, .1, 1.1])
        marks = {}
        for c in cameras:
            xy, valid = np.zeros((133, 2)), np.zeros(133)
            xy[9] = c.project(p)[0]
            valid[9] = .8
            marks[c.id] = xy, valid, np.zeros(4)
        marks['2'][0][9] += [40, 65]
        row = triangulated(cameras, marks)[9]
        self.assertEqual(row['support'], ['0', '1'])
        np.testing.assert_allclose(row['point_m'], p, atol=1e-7)
        self.assertEqual(triangulated(cameras, marks)[10]['status'], 'insufficient_views')

    def test_compatible_views_do_not_fabricate_branches(self):
        views = [look_at(str(i), eye, [0, 0, 1], 640, 480, 720)
                 for i, eye in enumerate(([0, 4, 1.5], [3, 3, 1.5], [-3, 3, 1.5]))]
        marks = {}
        for c in views:
            pts, conf = np.zeros((133, 2)), np.zeros(133)
            pts[7], pts[9] = c.project([0., 0., 1.3])[0], c.project([0., .2, 1.1])[0]
            conf[[7, 9]] = .9
            marks[c.id] = pts, conf, np.zeros(4)
        self.assertEqual(limb_pairs(views, marks)['left_forearm']['alternatives'], [])

    def test_primary_conflict_keeps_matching_endpoint_views_without_erasing_input(self):
        views = [look_at(str(i), eye, [0, 0, 1], 640, 480, 720)
                 for i, eye in enumerate(([0, 4, 1.5], [3, 3, 1.5], [-3, 3, 1.5]))]
        marks = {}
        for c in views:
            pts, conf = np.zeros((133, 2)), np.zeros(133)
            pts[7], pts[9] = c.project([0., 0., 1.3])[0], c.project([0., .2, 1.1])[0]
            conf[[7, 9, 10]] = .9
            marks[c.id] = pts, conf, np.zeros(4)
        conflict = {'left_forearm': {'primary': {'views': ['0', '1']}, 'alternatives': [{'views': ['0', '2']}]}}
        filtered, points = primary_observations(views, marks, {}, conflict)
        self.assertEqual(points[7]['support'], ['0','1'])
        self.assertEqual(points[9]['support'], ['0','1'])
        self.assertEqual(filtered['2'][1][9], 0.)
        self.assertEqual(filtered['2'][1][10], .9)
        self.assertEqual(marks['2'][1][9], .9)
