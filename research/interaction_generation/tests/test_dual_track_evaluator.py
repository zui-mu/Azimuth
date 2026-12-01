import unittest

import numpy as np

from interaction_generation.dual_track_evaluator import adapted_readings, support_patch
from interaction_generation.semantic_dedup import PoseEntry, deduplicate


class ProductEvaluationTests(unittest.TestCase):
    def test_only_explicitly_exempted_positive_pressure_is_optional(self):
        source = [{'id': 'seat', 'clauses': [
            {'kind': 'support', 'part': 'left_sole', 'surface': 'ground', 'value': 'bearing', 'required': True},
            {'kind': 'contact', 'part': 'left_sole', 'surface': 'ground', 'value': 'clearance', 'required': True}]}]
        result = adapted_readings(source, [{'body_part': 'left_sole', 'surface': 'ground'}])
        self.assertFalse(result[0]['clauses'][0]['required'])
        self.assertTrue(result[0]['clauses'][1]['required'])
        self.assertTrue(source[0]['clauses'][0]['required'])

    def test_point_or_line_contact_does_not_establish_area(self):
        normal = np.array([0., 0., 1.])
        line = np.array([[0, 0, 0], [.02, 0, 0], [.06, 0, 0]])
        bread = np.array([[0, 0, 0], [.03, 0, 0], [.03, .03, 0], [0, .03, 0]])
        self.assertEqual(support_patch(line, normal), 0.)
        self.assertAlmostEqual(support_patch(bread, normal), 9e-4)

    def test_dedup_translation_micro_changes_and_topology(self):
        joints = np.zeros((22, 3))
        joints[[1, 2, 16, 17], 0] = [-.12, .12, -.20, .20]
        joints[[12, 16, 17, 15], 2] = [.5, .45, .45, .65]
        joints[[18, 19, 20, 21], 2] = [.19, .18, 0., 0.]
        joints[[18, 19, 20, 21], 0] = [-.21, .26, -.19, .27]
        joints[[4, 5, 7, 8], 1] = [.35, .35, .4, .4]
        joints[[7, 8], 2] = -.4
        moved = joints + [1., .03, 0.]
        moved[20, 1] += .005
        forward = joints.copy()
        forward[[12, 15, 16, 17, 18, 19, 20, 21], 1] += .25
        contact = (('pelvis', 'seat', 'support'),)
        outcome = deduplicate([PoseEntry('seat', joints, contact, 'on'), PoseEntry('shift', moved, contact, 'on'),
                               PoseEntry('lean', forward, contact, 'on'), PoseEntry('under', joints, contact, 'under')])
        self.assertEqual(outcome['representative'], {'seat': 'seat', 'shift': 'seat', 'lean': 'lean', 'under': 'under'})
