import unittest

import numpy as np
import torch

from lift_study import calibrated_crop, camera_vector, HEIGHT_SCALE, scored
from azimuth.training.geometry_pose_net import project_joints


class LiftStudyTests(unittest.TestCase):
    def test_crop_preserves_projected_pixel_coordinates(self):
        camera = {'K': [[230, 0, 127], [0, 231, 93], [0, 0, 1]], 'R': np.eye(3),
                  't': [0, 0, 2], 'width': 256, 'height': 192}
        box = (31, 21, 199, 163)
        point = torch.tensor([[[.12, .34, -.3]]])
        full, _ = project_joints(point, camera_vector(camera)[None, None])
        crop, _ = project_joints(point, calibrated_crop(camera, box)[None, None])
        before = full * torch.tensor([256, 192])
        after = crop * torch.tensor([168, 142]) + torch.tensor([31, 21])
        torch.testing.assert_close(before, after)

    def test_scoring_counts_both_wrong_side_and_grounded_lifts(self):
        labels = torch.tensor([0, 1, 2])
        height = torch.tensor([[0., .001], [.020, .001], [.001, .030]])
        logits = torch.tensor([[7., 0., 0.], [0., 0., 7.], [0., 0., 7.]])
        estimate = torch.tensor([[0., 0.], [0., .020], [.001, .030]]) / HEIGHT_SCALE
        metrics = scored(logits, estimate, labels, height)
        self.assertEqual(metrics['state_correct'], 2)
        self.assertEqual(metrics['missed_raised_feet_at_5mm'], 1)
        self.assertAlmostEqual(metrics['raised_height_mae_mm'], 10., places=4)


if __name__ == '__main__':
    unittest.main()
