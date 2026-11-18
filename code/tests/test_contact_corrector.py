import unittest
from types import SimpleNamespace

import torch

try:
    from azimuth.training.contact_corrector import ContactCorrector
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.contact_corrector':
        raise
    from contact_corrector import ContactCorrector


class ContactCorrectorTests(unittest.TestCase):
    def setUp(self):
        mesh = SimpleNamespace(
            vertex_indices=torch.arange(8), floor_z=-0.18,
            left_heel=torch.tensor([0, 1]), left_forefoot=torch.tensor([2, 3]),
            right_heel=torch.tensor([4, 5]), right_forefoot=torch.tensor([6, 7]),
        )
        self.corrector = ContactCorrector(mesh)
        self.pose = torch.linspace(-.1, .1, 330).reshape(2, 55, 3)
        self.translation = torch.tensor([[.1, .2, .3], [.4, .5, .6]])
        self.vertices = torch.zeros(2, 8, 3)
        self.vertices[..., 2] = torch.tensor([-.184, -.181, -.19, -.179, -.18, -.177, -.17, -.16])

    def test_fresh_corrector_reproduces_base_pose_exactly(self):
        result, translation = self.corrector(self.pose, self.translation, self.vertices)
        self.assertTrue(torch.equal(result, self.pose))
        self.assertIs(translation, self.translation)

    def test_extreme_outputs_modify_only_bounded_leg_pitch(self):
        with torch.no_grad():
            self.corrector.head[-1].bias.fill_(100.)
            result, translation = self.corrector(self.pose, self.translation, self.vertices * 1000.)
        pitch_joints = [4, 5, 7, 8, 10, 11]
        self.assertGreater(float((result[:, pitch_joints, 0] - self.pose[:, pitch_joints, 0]).abs().min()), 0.)
        limits = torch.tensor([1., 1., 2., 2., 1.5, 1.5]).deg2rad()
        self.assertTrue(((result[:, pitch_joints, 0] - self.pose[:, pitch_joints, 0]).abs() <= limits + 1e-7).all())
        forbidden = torch.ones(55, 3, dtype=torch.bool)
        forbidden[pitch_joints, 0] = False
        self.assertTrue(torch.equal(result[:, forbidden], self.pose[:, forbidden]))
        self.assertIs(translation, self.translation)

    def test_contact_signal_provides_finite_training_gradients(self):
        result, _ = self.corrector(self.pose, self.translation, self.vertices)
        target = self.pose[:, [4, 5, 7, 8, 10, 11], 0] + .01
        (result[:, [4, 5, 7, 8, 10, 11], 0] - target).square().mean().backward()
        gradients = [param.grad for param in self.corrector.parameters()]
        self.assertTrue(all(grad is not None and torch.isfinite(grad).all() for grad in gradients))
        self.assertGreater(float(self.corrector.head[-1].bias.grad.abs().sum()), 0.)

    def test_signed_gaps_track_minimum_per_anatomical_region(self):
        gaps = self.corrector.foot_gaps(self.vertices)
        expected = torch.tensor([-.004, -.010, 0., .010]).expand(2, -1)
        torch.testing.assert_close(gaps, expected)


if __name__ == '__main__':
    unittest.main()
