import unittest

import torch

try:
    from azimuth.training.upper_body_metrics import summarize
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.upper_body_metrics':
        raise
    from upper_body_metrics import summarize


class UpperBodyMetricsTests(unittest.TestCase):
    def setUp(self):
        rotation = torch.eye(3, dtype=torch.float64).flatten()
        self.cameras = torch.stack([
            torch.cat((rotation, torch.tensor([-x, 0., 0., .5, .5, .5, .5], dtype=torch.float64)))
            for x in (0., 1., -1.)
        ])
        self.joints = torch.tensor([[[.1, .2, 2.]] * 6, [[.5, .2, 2.]] * 6], dtype=torch.float64)
        self.mean = torch.tensor([[.3, .2, 2.]] * 6, dtype=torch.float64)
        self.targets = torch.tensor(
            [[[[.525, .55]] * 6, [[.275, .55]] * 6, [[.775, .55]] * 6],
             [[[.625, .55]] * 6, [[.375, .55]] * 6, [[.875, .55]] * 6]], dtype=torch.float64,
        )
        self.visible = torch.ones((2, 3, 6), dtype=torch.bool)
        self.confidence = torch.ones((2, 3, 6), dtype=torch.float64)

    def score(self, points=None):
        return summarize(self.targets if points is None else points, self.confidence, self.targets,
                         self.visible, self.cameras, self.joints, self.mean,
                         [(0, 1, 2)], ['a', 'b'], ['front', 'side', 'back'])

    def test_swap_uses_same_visibility_support_for_all_comparisons(self):
        self.visible[:] = False
        self.visible[:, 0, 0] = True
        self.visible[0, 1, 0] = True
        predictions = self.targets.clone()
        predictions[0, 1, 0, 0] += 50 / 192
        result = self.score(predictions)
        self.assertAlmostEqual(result['two_dimensional']['predicted_px'], 50 / 3)
        swap = result['same_camera_swap']
        self.assertEqual(swap['count'], 2)
        self.assertAlmostEqual(swap['correct_px'], 0.)
        self.assertAlmostEqual(swap['training_mean_px'], 9.6)
        self.assertAlmostEqual(swap['swapped_vs_original_px'], 19.2)
        self.assertAlmostEqual(swap['swapped_vs_donor_px'], 0.)
        self.assertAlmostEqual(swap['direction_agreement'], 1.)

    def test_missing_triangulations_stay_in_comparison_with_prior(self):
        self.confidence[1] = .49
        self.visible[0, 2] = False
        tri = self.score()['three_dimensional']
        self.assertEqual(tri['eligible_count'], 12)
        self.assertEqual(tri['triangulated_count'], 6)
        self.assertAlmostEqual(tri['coverage'], .5)
        self.assertAlmostEqual(tri['training_mean_mm'], 200., places=4)
        self.assertAlmostEqual(tri['with_mean_fallback_mm'], 100., delta=.2)
        self.assertLess(tri['paired_triangulated_mm'], .4)
        self.assertLess(tri['true_pixel_oracle_mm'], .4)

    def test_constant_image_predictions_do_not_follow_donor(self):
        constant = self.targets[:1].expand_as(self.targets)
        swap = self.score(constant)['same_camera_swap']
        self.assertEqual(swap['informative_count'], 36)
        self.assertEqual(swap['direction_agreement'], 0.)
        self.assertAlmostEqual(swap['correct_px'], swap['swapped_vs_original_px'])
        self.assertAlmostEqual(swap['mean_predicted_displacement_px'], 0.)


if __name__ == '__main__':
    unittest.main()
