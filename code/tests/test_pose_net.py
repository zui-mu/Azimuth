import unittest

import torch

from azimuth.training.pose_net import MultiViewPose, unpack_pose, fk_joints


class MultiViewPoseTests(unittest.TestCase):
    def test_output_uses_images_and_is_invariant_to_camera_image_pair_order(self):
        torch.manual_seed(7)
        net = MultiViewPose().eval()
        images = torch.randn(1, 3, 3, 144, 192)
        cameras = torch.randn(1, 3, 16)
        order = [2, 0, 1]
        with torch.no_grad():
            result = net(images, cameras)
            reordered = net(images[:, order], cameras[:, order])
            black = net(torch.zeros_like(images), cameras)
        self.assertEqual(result.shape, (1, 69))
        torch.testing.assert_close(result, reordered)
        self.assertGreater((result - black).abs().max().item(), 1e-6)

    def test_native_pack_keeps_fixed_hand_and_face(self):
        template = torch.zeros(55, 3)
        template[25:] = 0.2
        pose, translation = unpack_pose(torch.arange(69.).repeat(2, 1), template)
        self.assertEqual(pose.shape, (2, 55, 3))
        torch.testing.assert_close(pose[1, 22:], template[22:])
        torch.testing.assert_close(translation[0], torch.tensor([66., 67., 68.]))

    def test_batched_fk_moves_child_and_respects_root_pivot(self):
        rest = torch.zeros(55, 3)
        rest[0:2, 0] = torch.tensor([1., 2.])
        offsets = rest[1:] - rest[0]
        pose = torch.zeros(2, 55, 3, requires_grad=True)
        with torch.no_grad():
            pose[1,0,2] = torch.pi/2
        points = fk_joints(pose, torch.zeros(2,3), rest, offsets, (0,)*54, torch.eye(3))
        torch.testing.assert_close(points[0,:2], rest[:2])
        torch.testing.assert_close(points[1,:2], torch.tensor([[1.,0.,0.],[1.,1.,0.]]))
        points.sum().backward()
        self.assertTrue(torch.isfinite(pose.grad).all())

