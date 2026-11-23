from unittest import TestCase

import torch

from check_output import _pad_details, _projection, _responsive


class MetricsTest(TestCase):
    def test_projection_uses_non_square_pixels_and_reference_frame_mask(self):
        camera = torch.tensor([1., 0., 0., 0., 1., 0., 0., 0., 1.,
                               0., 0., 0., 1., 1., .5, .5])
        cameras = camera.view(1, 1, 16).expand(1, 3, 16)
        reference = torch.zeros(1, 22, 3)
        reference[..., 2] = 1.
        reference[:, 17, 0] = 1.  # outside all three frames
        predicted = reference.clone()
        predicted[:, 16] += torch.tensor([.125, .125, 0.])
        predicted[:, 17, 0] += 100.
        projections = _projection(predicted, reference, cameras)
        self.assertEqual(len(projections["shoulder"][0]), 3)
        torch.testing.assert_close(projections["shoulder"][0], torch.full((3,), 80.))
        self.assertEqual(len(projections["wrist"][0]), 6)
        self.assertEqual(len(projections["knee"][0]), 6)

    def test_pad_details_preserve_roles_spatial_error_and_sign(self):
        measured = torch.zeros(4, 3)
        measured[2:] = torch.tensor([[.003, 0., -.004], [.005, .012, .002]])
        ref = torch.zeros_like(measured)
        details = _pad_details(measured, ref, torch.tensor(.001), ("right",))
        self.assertFalse(details[0]["expected_support"])
        self.assertTrue(details[2]["expected_support"])
        self.assertAlmostEqual(details[2]["error_mm"], 5.)
        self.assertAlmostEqual(details[2]["height_mm"], -5., places=5)
        self.assertAlmostEqual(details[3]["height_mm"], 1., places=5)

    def test_responsive_requires_half_target_change_and_fixed_drift_at_most_5mm(self):
        passing = dict(eligible=True, passes=True, fixed_pad_drift_mm=5.)
        self.assertTrue(_responsive(passing))
        self.assertFalse(_responsive(dict(passing, fixed_pad_drift_mm=5.001)))
        self.assertFalse(_responsive(dict(passing, passes=False)))
        self.assertFalse(_responsive(dict(passing, eligible=False)))