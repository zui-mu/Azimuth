import unittest

import cv2
import numpy as np

from interaction_generation.p6b_image_gate import measure
from interaction_generation.p6e_rim import measure_rim


class BoundedRimTests(unittest.TestCase):
    def setUp(self):
        shape = (190, 240)
        self.expected = np.zeros(shape, bool)
        self.expected[24:168, 18:222] = True
        self.rim = np.zeros(shape, bool)
        self.rim[80, 46:194] = True
        self.person = np.zeros(shape, bool)
        self.rgb = np.full((*shape, 3), 245, np.uint8)
        self.rgb[self.expected] = (83, 141, 192)
        self.dark = (35, 73, 102)

    def gate(self):
        return measure_rim(self.rgb, self.expected, self.rim, self.person)

    def test_aligned_oblique_and_vertical_edges(self):
        for start, end in [((42, 49), (195, 101)), ((108, 41), (108, 145))]:
            with self.subTest(end=end):
                rim = np.zeros(self.rim.shape, np.uint8)
                cv2.line(rim, start, end, 1)
                y, x = np.indices(rim.shape)
                dx, dy = np.subtract(end, start)
                side = (y - start[1]) * dx >= (x - start[0]) * dy
                rgb = self.rgb.copy()
                rgb[self.expected & side] = self.dark
                result = measure_rim(rgb, self.expected, rim.astype(bool), self.person)
                self.assertEqual(result['status'], 'pass')
                self.assertGreater(result['local']['inlier_fraction'], .90)

    def test_distant_parallel_edge_is_unmatched(self):
        self.rgb[128:168, 18:222] = self.dark
        result = self.gate()
        self.assertEqual(result['status'], 'reject')
        self.assertEqual(result['local']['matched_pixels'], 0)
        self.assertIsNone(result['local']['mean_edge_px'])
        self.assertGreater(result['local']['frozen_mean_edge_px'], 40)
        self.assertIsNone(result['local']['occlusion_label'])

    def test_minority_of_good_matches_cannot_hide_missing_or_displaced_majority(self):
        self.rgb[80:168, 18:71] = self.dark
        for displaced_y in (94, 128):
            with self.subTest(displaced_y=displaced_y):
                self.rgb[displaced_y:168, 71:222] = self.dark
                result = self.gate()
                self.assertEqual(result['status'], 'reject')
                self.assertLess(result['local']['inlier_fraction'], .25)
                self.rgb[80:168, 71:222] = self.rgb[50, 71]

    def test_sustained_local_warp_rejects_even_with_good_overall_median(self):
        self.rgb[80:168, 18:222] = self.dark
        self.rgb[80:94, 97:121] = self.rgb[50, 71]
        result = self.gate()
        self.assertEqual(result['status'], 'reject')
        self.assertLess(result['local']['median_edge_px'], 2)
        self.assertGreater(result['local']['offset_pixels'], 12)
        self.assertIsNone(result['local']['occlusion_label'])

    def test_crossing_texture_is_not_a_tangential_edge(self):
        self.rgb[24:168, 18:222:4] = self.dark
        result = self.gate()
        self.assertEqual(result['status'], 'reject')
        self.assertEqual(result['local']['matched_pixels'], 0)

    def test_normal_search_cannot_jump_a_foreground_strip(self):
        self.person[86:89, 20:220] = True
        self.rgb[94:168, 18:222] = self.dark
        result = self.gate()
        self.assertEqual(result['status'], 'reject')
        self.assertEqual(result['local']['matched_pixels'], 0)
        self.assertIsNone(result['local']['occlusion_label'])

    def test_three_station_visible_island_keeps_its_middle_correspondence(self):
        self.rgb[80:168, 18:222] = self.dark
        self.person[68:92, 100] = True
        self.person[68:92, 110] = True
        result = self.gate()
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(result['local']['unmatched_pixels'], 0)

    def test_true_foreground_can_explain_missing_evidence_without_passing_it(self):
        self.rgb[80:168, 18:222] = self.dark
        self.person[73:85, 32:209] = True
        result = self.gate()
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertEqual(result['reasons'], ['interaction_rim_occluded'])
        self.assertEqual(result['local']['occlusion_label'], 'foreground_supported')
        self.assertEqual(result['local']['foreground_rim_pixels'], 148)

    def test_rejection_with_masked_near_edges_keeps_occlusion_diagnostic_only(self):
        self.rgb[75:168, 18:222] = self.dark
        self.person[73:77, 22:220] = True
        result = self.gate()
        self.assertEqual(result['status'], 'reject')
        self.assertEqual(result['local']['matched_pixels'], 0)
        self.assertEqual(result['local']['occlusion_label'], 'foreground_supported')

    def test_dilation_alone_cannot_support_an_occlusion_label(self):
        self.person[77, 39:202] = True
        result = self.gate()
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertEqual(result['local']['foreground_rim_pixels'], 0)
        self.assertIsNone(result['local']['occlusion_label'])

    def test_occlusion_label_requires_strong_global_agreement(self):
        self.person[73:85, 32:209] = True
        self.rgb[24:36, 18:222] = 245
        result = self.gate()
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertIsNone(result['local']['occlusion_label'])

    def test_high_iou_alone_cannot_explain_an_occluded_rim(self):
        self.person[73:85, 32:209] = True
        self.rgb[102:110, 75:135] = 245
        result = self.gate()
        self.assertGreater(result['global_metrics']['iou'], .98)
        self.assertGreater(result['global_metrics']['symmetric_edge_px'], 5)
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertIsNone(result['local']['occlusion_label'])

    def test_missing_person_and_global_rejection_follow_frozen_gate(self):
        self.rgb[:, 18:100] = 245
        for person in (None, self.person):
            with self.subTest(missing=person is None):
                frozen = measure(self.rgb, self.expected, self.rim, person)
                result = measure_rim(self.rgb, self.expected, self.rim, person)
                for field in ('status', 'reasons', 'global_metrics'):
                    self.assertEqual(result[field], frozen[field])
