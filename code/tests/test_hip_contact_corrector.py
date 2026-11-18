import unittest
from types import SimpleNamespace

import torch

try:
    from azimuth.training.hip_contact_corrector import HipContactCorrector, HIP_PITCH_JOINTS
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.hip_contact_corrector':
        raise
    from hip_contact_corrector import HipContactCorrector, HIP_PITCH_JOINTS


class HipContactCorrectorTests(unittest.TestCase):
    def setUp(self):
        mesh = SimpleNamespace(
            vertex_indices=torch.arange(8), floor_z=-0.18, seat_z=0.02,
            seat_low=torch.tensor([-.3, -.2]), seat_high=torch.tensor([.3, .2]),
            left_heel=torch.tensor([0]), left_forefoot=torch.tensor([1]),
            right_heel=torch.tensor([2]), right_forefoot=torch.tensor([3]),
            left_seat=torch.tensor([4, 5]), right_seat=torch.tensor([6, 7]),
        )
        self.corrector = HipContactCorrector(mesh)
        self.pose = torch.linspace(-.1, .1, 330).reshape(2, 55, 3)
        self.translation = torch.tensor([[.1, .2, .3], [.4, .5, .6]])
        self.vertices = torch.tensor([
            [-.1, .3, -.184], [-.1, .4, -.182], [.1, .3, -.179], [.1, .4, -.177],
            [-.1, .0, .022], [-.1, .3, -.04], [.1, .23, .028], [.1, .33, .029],
        ]).expand(2, -1, -1)

    def test_initial_transform_is_identity_and_training_signal_reaches_hips(self):
        result, translation = self.corrector(self.pose, self.translation, self.vertices)
        self.assertTrue(torch.equal(result, self.pose))
        self.assertIs(translation, self.translation)
        (result[:, [1, 2], 0] - .05).square().mean().backward()
        gradient = self.corrector.head[-1].bias.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient[:2].abs().sum()), 0.)

    def test_extreme_correction_preserves_root_and_upper_body_exactly(self):
        with torch.no_grad():
            self.corrector.head[-1].bias.fill_(100.)
            result, translation = self.corrector(self.pose, self.translation, self.vertices)
        expected_degrees = torch.tensor([.45, .45, 1., 1., 2., 2., 1.5, 1.5])
        change = (result[:, HIP_PITCH_JOINTS, 0] - self.pose[:, HIP_PITCH_JOINTS, 0]).rad2deg()
        torch.testing.assert_close(change, expected_degrees.expand_as(change), atol=1e-6, rtol=1e-6)
        allowed = torch.zeros(55, 3, dtype=torch.bool)
        allowed[list(HIP_PITCH_JOINTS), 0] = True
        self.assertTrue(torch.equal(result[:, ~allowed], self.pose[:, ~allowed]))
        self.assertIs(translation, self.translation)

    def test_seat_gaps_use_only_vertices_inside_seat_footprint(self):
        values = self.corrector.seat_gaps(self.vertices)
        expected = torch.tensor([.002, .05]).expand_as(values)
        torch.testing.assert_close(values, expected)


if __name__ == '__main__':
    unittest.main()
