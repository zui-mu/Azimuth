import unittest

import torch

try:
    from azimuth.training.geometry_pose_net import (
        GeometryPose,
        project_joints,
        triangulate_joints,
    )
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.geometry_pose_net':
        raise
    try:
        from geometry_pose_net import GeometryPose, project_joints, triangulate_joints
    except ModuleNotFoundError as staged_error:
        if staged_error.name != 'geometry_pose_net':
            raise
        GeometryPose = project_joints = triangulate_joints = None

from azimuth.training.pose_net import MultiViewPose


def calibrated_pair():
    # Camera 0 is at the origin facing +Z. Camera 1 is at (3,0,0) facing -X.
    first = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, .8, 1, .5, .4]
    second = [0, 0, 1, 0, 1, 0, -1, 0, 0, 0, 0, 3, .6, .9, .1, .3]
    return torch.tensor([[first, second]], dtype=torch.float64)


class GeometryTests(unittest.TestCase):
    def test_projection_matches_both_hand_computed_camera_coordinates(self):
        self.assertIsNotNone(project_joints)
        points = torch.tensor([[[1., .4, 2.]]], dtype=torch.float64)
        expected_xy = torch.tensor([[[[.9, .6]], [[.7, .48]]]], dtype=torch.float64)
        xy, depth = project_joints(points, calibrated_pair())
        torch.testing.assert_close(xy, expected_xy)
        torch.testing.assert_close(depth, torch.tensor([[[2.], [2.]]], dtype=torch.float64))

    def test_two_rays_triangulate_in_chair_frame_and_backpropagate(self):
        self.assertIsNotNone(triangulate_joints)
        cameras = calibrated_pair()
        pixels = torch.tensor([[[[.9, .6]], [[.7, .48]]]], dtype=torch.float64, requires_grad=True)
        confidence = torch.tensor([[[.9], [.3]]], dtype=torch.float64, requires_grad=True)
        points, reliable = triangulate_joints(pixels, cameras, confidence)
        self.assertTrue(reliable.item())
        torch.testing.assert_close(points, torch.tensor([[[1., .4, 2.]]], dtype=points.dtype), atol=2e-4, rtol=0)
        points.square().sum().backward()
        self.assertTrue(torch.isfinite(pixels.grad).all())
        self.assertGreater(pixels.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(confidence.grad).all())

    def test_single_view_and_parallel_rays_are_explicitly_invalid(self):
        self.assertIsNotNone(triangulate_joints)
        cameras = calibrated_pair()[:, :1].expand(-1, 2, -1).clone()
        pixels = torch.tensor([[[[.5, .4], [.5, .4], [.5, .4]],
                                [[.5, .4], [.6, .4], [.5, .4]]]], dtype=torch.float64, requires_grad=True)
        confidence = torch.tensor([[[1., 1., 0.], [1., 0., 0.]]], dtype=torch.float64)
        points, reliable = triangulate_joints(pixels, cameras, confidence)
        self.assertFalse(reliable.any())
        self.assertTrue(torch.equal(points, torch.zeros_like(points)))
        points.sum().backward()
        self.assertTrue(torch.isfinite(pixels.grad).all())

    def test_shared_initial_prediction_matches_original_network(self):
        self.assertIsNotNone(GeometryPose)
        torch.manual_seed(31)
        direct = MultiViewPose()
        torch.manual_seed(31)
        geometry = GeometryPose()
        images = torch.ones(1, 2, 3, 80, 96)
        cameras = calibrated_pair().float()
        original = direct(images, cameras)
        predicted, auxiliary = geometry(images, cameras, return_geometry=True)
        torch.testing.assert_close(predicted, original, atol=0, rtol=0)
        self.assertEqual(auxiliary['heatmap_logits'].shape, (1, 2, 13, 10, 12))
        self.assertTrue(torch.isfinite(auxiliary['pixels']).all())


if __name__ == '__main__':
    unittest.main()
