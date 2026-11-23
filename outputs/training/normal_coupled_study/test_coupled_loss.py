import math
import unittest

import torch

from azimuth.body import MODEL_TO_CHAIR
from coupled_loss import relative_height_loss, root_anchor_loss


class RelativeHeightTests(unittest.TestCase):
    def test_each_pose_is_translation_invariant(self):
        truth = torch.zeros(2, 4, 3, dtype=torch.float64)
        guess = truth.clone()
        guess[..., 2] = torch.tensor([[.005, .010, -.002, -.004], [.012, -.009, .016, -.013]])
        predicted_pelvis = torch.tensor([.3, .2], dtype=guess.dtype)
        reference_pelvis = torch.tensor([.31, .19], dtype=guess.dtype)
        support = torch.tensor([[True, True], [False, True]])
        shift_guess = torch.tensor([.5, -.21], dtype=guess.dtype)
        shift_truth = torch.tensor([-.03, .7], dtype=guess.dtype)
        shifted_guess, shifted_truth = guess.clone(), truth.clone()
        shifted_guess[..., 2] += shift_guess[:, None]
        shifted_truth[..., 2] += shift_truth[:, None]
        initial = relative_height_loss(guess, truth, predicted_pelvis, reference_pelvis, support)
        moved = relative_height_loss(shifted_guess, shifted_truth, predicted_pelvis + shift_guess,
                                     reference_pelvis + shift_truth, support)
        torch.testing.assert_close(initial, moved, rtol=0, atol=1.e-14)

    def test_bilateral_uses_exact_reference_for_corresponding_pads(self):
        truth = torch.zeros(1, 4, 3)
        truth[0, :, 2] = torch.tensor([.002, .010, .005, .012])
        guess = truth.clone()
        guess[0, :2, 2] += .005
        guess.requires_grad_()
        pelvis = torch.zeros(1)
        value = relative_height_loss(guess, truth, pelvis, pelvis, torch.tensor([[True, True]]))
        self.assertAlmostEqual(value.item(), .03, places=6)
        value.backward()
        self.assertTrue((guess.grad[0, :2, 2] > 0).all())
        self.assertTrue((guess.grad[0, 2:, 2] < 0).all())
        self.assertTrue((guess.grad[..., :2] == 0).all())

    def test_unilateral_mirror_masks_and_empty_bilateral_gradient(self):
        truth = torch.zeros(2, 4, 3)
        guess = truth.clone()
        guess[0, :, 2] = torch.tensor([.005, .005, 10., 10.])
        guess[1, :, 2] = torch.tensor([10., 10., .005, .005])
        guess.requires_grad_()
        pelvis = torch.zeros(2, requires_grad=True)
        support = torch.tensor([[True, False], [False, True]])
        value = relative_height_loss(guess, truth, pelvis, pelvis.detach(), support)
        self.assertAlmostEqual(value.item(), .02, places=6)
        value.backward()
        self.assertTrue((guess.grad[0, 2:] == 0).all())
        self.assertTrue((guess.grad[1, :2] == 0).all())
        self.assertTrue((pelvis.grad < 0).all())

    def test_empty_support_has_zero_connected_gradient(self):
        points = torch.zeros(1, 4, 3, requires_grad=True)
        height = torch.zeros(1, requires_grad=True)
        value = relative_height_loss(points, points, height, height, torch.zeros(1, 2, dtype=torch.bool))
        self.assertEqual(value.item(), 0.)
        value.backward()
        self.assertTrue((points.grad == 0).all())
        self.assertTrue((height.grad == 0).all())


class RootAnchorTests(unittest.TestCase):
    def setUp(self):
        self.zero_pose = torch.zeros(1, 55, 3, dtype=torch.float64)
        self.zero_translation = torch.zeros(1, 3, dtype=torch.float64)
        self.basis = self.zero_pose.new_tensor(MODEL_TO_CHAIR)

    def loss_for(self, pose, translation):
        return root_anchor_loss(pose, self.zero_pose, translation, self.zero_translation, self.basis)

    def test_native_y_is_scene_yaw_and_has_no_penalty(self):
        pose = self.zero_pose.clone()
        pose[0, 0, 1] = math.pi / 3
        torch.testing.assert_close(self.loss_for(pose, self.zero_translation), pose.new_zeros(()))

    def test_reference_tilt_is_not_a_forced_upright_pose(self):
        ref = self.zero_pose.clone()
        ref[0, 0, 0] = .2
        value = root_anchor_loss(ref, ref, self.zero_translation, self.zero_translation, self.basis)
        self.assertEqual(value.item(), 0.)
        self.assertGreater(self.loss_for(ref, self.zero_translation).item(), 0.)

    def test_only_root_and_chair_xyz_receive_gradients(self):
        pose = self.zero_pose.clone()
        pose[0, 0, 0] = math.radians(3)
        pose[0, 12, 1] = .5
        pose.requires_grad_()
        translation = torch.tensor([[.005, -.005, .005]], dtype=pose.dtype, requires_grad=True)
        value = self.loss_for(pose, translation)
        value.backward()
        self.assertGreater(pose.grad[0, 0, 0].item(), 0.)
        self.assertTrue((pose.grad[0, 1:] == 0).all())
        self.assertTrue((translation.grad * translation > 0).all())


if __name__ == "__main__":
    unittest.main()
