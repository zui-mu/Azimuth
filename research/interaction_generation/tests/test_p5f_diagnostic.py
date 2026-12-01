import unittest

import numpy as np

from interaction_generation.p5f_geometry import contact_deficit, stratified
from interaction_generation.p5f_replay import distinct_trials, gate_outcomes, material_progress


class P5FDiagnosticTests(unittest.TestCase):
    def test_finite_contact_deficit_keeps_sign_and_sample_count(self):
        vertices = np.array([[0., 0., -.001], [0., 0., .004], [0., 0., .022]])
        edge = dict(body_part='left_sole', surface='ground', role='support', samples=[0, 1, 2])
        result = contact_deficit(vertices, None, edge)
        self.assertEqual((result['close_count'], result['required_count']), (1, 3))
        self.assertAlmostEqual(result['missing_gap_mm'], 12.)
        self.assertEqual(result['status'], 'fail')

    def test_sampling_is_reproducible_and_stratified_in_every_dimension(self):
        first = stratified(12, 7, 1103)
        np.testing.assert_array_equal(first, stratified(12, 7, 1103))
        np.testing.assert_array_equal(np.sort((first*12).astype(int), axis=0),
                                      np.broadcast_to(np.arange(12)[:, None], (12, 7)))

    def test_only_single_gate_removal_can_be_credited(self):
        self.assertEqual(gate_outcomes(['cad_ratchet'], True), ['cad_gate', 'depth_extent_ratchet'])
        self.assertEqual(gate_outcomes(['support_gate'], False), [])
        self.assertEqual(gate_outcomes(['cad_gate', 'ground'], True), [])

    def test_geometry_and_contact_progress_are_compared_separately(self):
        self.assertEqual(material_progress((4., 5., 2, 8.), (8., 3., 2, 7.)), ['missing_contact_gap'])
        self.assertEqual(material_progress((4., 5., 2, 8.), (4., 3., 2, 8.)), ['maximum_depth'])

    def test_trace_deduplicates_repeated_line_hits_without_hiding_conflicts(self):
        event = dict(stage='A', iteration=0, scale=1., proposal='gn')
        row = dict(event=event, candidate_sha256='same')
        self.assertEqual(distinct_trials([row, dict(row)]), [row])
        with self.assertRaises(ValueError):
            distinct_trials([row, dict(row, candidate_sha256='changed')])
