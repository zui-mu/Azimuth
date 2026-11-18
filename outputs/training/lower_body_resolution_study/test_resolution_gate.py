import unittest

import torch

from azimuth.training.geometry_pose_net import project_joints
from resolution_gate import apply_gate, calibrate_gate, make_evidence, summarize_gate


FLOOR = -.45
PARAMETERS = {
    'max_pair_error_mm': 12., 'ground_distance_mm': 10., 'min_measured_lift_mm': 5.,
    'max_height_difference_mm': 15., 'min_probability': .5, 'minimum_lift_stations': 2,
}


def observe(heights, category, predicted_heights=None, *, drop_views=(), outlier_view=None):
    prior = torch.zeros(10, 3)
    prior[6:, 0] = torch.tensor([-.12, -.12, .12, .12])
    prior[6:, 1] = torch.tensor([-.10, .10, -.10, .10])
    prior[6:, 2] = FLOOR
    points = prior.unsqueeze(0).expand(len(heights), -1, -1).clone()
    points[:, 6:, 2] += torch.tensor(heights).repeat_interleave(2, dim=1)
    cameras = torch.zeros(len(heights), 3, 16)
    cameras[..., :9] = torch.eye(3).flatten()
    cameras[..., 9] = torch.tensor([-.55, .15, .38])
    cameras[..., 10] = torch.tensor([.00, .28, -.38])
    cameras[..., 11] = 2.
    cameras[..., 12:14] = .8
    cameras[..., 14:16] = .5
    pixels, _ = project_joints(points, cameras)
    confidence = torch.ones_like(pixels[..., 0])
    for view in drop_views:
        confidence[:, view, 6:] = 0.
    if outlier_view is not None:
        pixels[:, outlier_view, 6:, 0] += .1
    leg = torch.cat(((points - prior) / .10, torch.ones_like(points[..., :1])), dim=-1).flatten(1)
    ankle = torch.ones((len(heights), 2), dtype=torch.bool)
    logits = torch.nn.functional.one_hot(torch.tensor(category), num_classes=3).float() * 5.
    prediction = torch.tensor(heights if predicted_heights is None else predicted_heights) / .05
    return make_evidence(logits, prediction, leg, ankle, pixels, confidence, cameras, prior, FLOOR)


class ResolutionGateTests(unittest.TestCase):
    def test_cannot_verify_a_foot_seen_by_only_one_camera(self):
        result = observe([[.020, .002]], [1], drop_views=(0, 2))
        self.assertFalse(apply_gate(result, PARAMETERS).item())

    def test_rejects_wrong_side_wrong_height_and_double_lift(self):
        result = observe([[.025, .002], [.025, .002], [.025, .002], [.025, .026]],
                         [1, 2, 1, 1], [[.026, .002], [.002, .025], [.080, .002], [.025, .002]])
        self.assertEqual(apply_gate(result, PARAMETERS).tolist(), [True, False, False, False])

    def test_uses_consistent_pair_when_third_view_is_an_outlier(self):
        result = observe([[.025, .002]], [1], outlier_view=2)
        self.assertTrue(apply_gate(result, PARAMETERS).item())

    def test_calibration_limits_false_lifts_without_counting_unknown_as_correct(self):
        result = observe([[.002, .002], [.007, .002], [.003, .002], [.015, .001]],
                         [0, 1, 1, 1], [[.002, .002], [.008, .002], [.012, .002], [.015, .001]])
        labels = torch.tensor([0, 0, 0, 1])
        params, calibration = calibrate_gate(result, labels)
        stats = summarize_gate(result, labels, apply_gate(result, params))
        self.assertEqual(stats['accepted_false_ground_lifts'], 0)
        self.assertEqual(stats['accepted_correct_lifts'], 1)
        self.assertEqual(stats['accepted_correct'], 2)
        self.assertEqual(stats['unknown_cases'], 2)
        self.assertTrue(calibration['constraint_satisfied_with_lift_coverage'])

    def test_empty_coverage_does_not_satisfy_the_calibration_objective(self):
        result = observe([[.020, .002]], [1], drop_views=(0, 2))
        _, stats = calibrate_gate(result, torch.tensor([1]))
        self.assertFalse(stats['constraint_satisfied_with_lift_coverage'])


if __name__ == '__main__':
    unittest.main()
