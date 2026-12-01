import unittest

import numpy as np

from interaction_generation.p6a_area import clipped_patch, load_interval, attribution
from interaction_generation.p6a_probes import bounded_rows, witness_status


class ChairAreaAuditTests(unittest.TestCase):
    def test_partial_triangle_and_finite_face_are_measured(self):
        # 4 cm² square, triangulated along the diagonal, plus a high sloping patch.
        a, b, c, d = np.array([[0, 0, 0], [.02, 0, 0], [.02, .02, 0], [0, .02, 0]])
        seat = np.array([[a, b, c], [a, c, d]])
        skin = np.array([[a, c, b], [a, d, c]]) + [0, 0, .001]
        area, count = clipped_patch(skin, seat, .002)
        self.assertAlmostEqual(area, 4.)
        self.assertEqual(count, 2)
        self.assertEqual(clipped_patch(skin + [0, 0, .003], seat, .002), (0., 0))
        self.assertEqual(clipped_patch(skin[:, ::-1], seat, .002), (0., 0))
        skin[0, 0, 2] = .003
        area, count = clipped_patch(skin, seat, .002)
        self.assertAlmostEqual(area, 3.5)
        self.assertEqual(count, 2)
        area, _ = clipped_patch(skin + [.01, 0, 0], seat, .01)
        self.assertAlmostEqual(area, 2.)

    def test_lp_distinguishes_optional_but_admitted_seat(self):
        same_site = dict(status='pass', role='support', points_m=[[0, 0, 0]], normals=[[0, 0, 1]])
        rows = [dict(same_site, body_part='pelvis', surface='seat'),
                dict(same_site, body_part='left_sole', surface='ground')]
        result = load_interval([0, 0, 1], rows)
        self.assertAlmostEqual(result['min_load_ratio'], .01)
        self.assertAlmostEqual(result['max_load_ratio'], .99)
        self.assertEqual(result['without_seat'], 'pass')
        rows[0]['status'] = 'fail'
        self.assertIsNone(load_interval([0, 0, 1], rows)['min_load_ratio'])

    def test_mixed_gate_precedes_area_attribution(self):
        self.assertEqual(attribution(True, 5., 0., 4.), 'mixed_failure_gates')
        self.assertEqual(attribution(False, 5., 0., 4.), 'metric_undercount')
        self.assertEqual(attribution(False, 3., 0., 4.), 'insufficient_contact_patch')


class WitnessProbeTests(unittest.TestCase):
    def test_design_is_reproducible_and_stays_in_bounds(self):
        bounds = {'x': [-2, 3], 'z': [0, 4]}
        a = bounded_rows(bounds, 9, 1103)
        self.assertEqual(a, bounded_rows(bounds, 9, 1103))
        self.assertEqual(len(a), 9)
        self.assertTrue(all(-2 <= p['x'] <= 3 and 0 <= p['z'] <= 4 for p in a))

    def test_only_strict_and_macro_pass_is_a_witness(self):
        self.assertEqual(witness_status([{'strict': True, 'semantic': False}]),
                         'not_found_within_tested_bounds')
        self.assertEqual(witness_status([{'strict': True, 'semantic': True}]),
                         'certified_witness_found')
