import math
import unittest

import torch
from torch import nn

from azimuth.body import BodyModel, MODEL_TO_CHAIR

try:
    from azimuth.training.mesh_training import MeshTraining
except ModuleNotFoundError as error:
    if error.name != 'azimuth.training.mesh_training':
        raise
    from mesh_training import MeshTraining


class SmallBody(nn.Module):
    forward = BodyModel.forward

    def __init__(self):
        super().__init__()
        template = torch.tensor([[.10, -.60, -.10], [-.10, -.60, -.10],
                                 [.10, -1.30, -.06], [.10, -1.30, .05],
                                 [-.10, -1.30, -.06], [-.10, -1.30, .05],
                                 [.30, -.40, .03]])
        weights = torch.zeros((len(template), 55))
        weights[:, 0] = 1
        self.parents = (0,) * 54
        self.register_buffer('template', template)
        self.register_buffer('rest_joints', torch.zeros((55, 3)))
        self.register_buffer('joint_offsets', torch.zeros((54, 3)))
        self.register_buffer('pose_basis', torch.zeros((len(template) * 3, 54 * 9)))
        self.register_buffer('model_to_chair', torch.from_numpy(MODEL_TO_CHAIR.copy()))
        self.register_buffer('weights', weights)


CHAIR = {'floor_z': -.45, 'seat_contact': {'x': [-.23, .23], 'y': [-.22, .22], 'z': 0.},
         'collision_boxes': [{'name': 'seat', 'min': [-.23, -.22, -.028], 'max': [.23, .22, 0.]}]}


class MeshTrainingTests(unittest.TestCase):
    def setUp(self):
        self.study = MeshTraining(SmallBody(), CHAIR)
        self.reference = torch.tensor([[[.10, 0., .002], [-.10, 0., .002],
                                        [.10, .40, -.449], [.10, .42, -.448],
                                        [-.10, .40, -.35], [-.10, .42, -.34],
                                        [.40, .30, .05]]])

    def test_subset_skinning_respects_native_translation_and_rotation(self):
        pose = torch.zeros((2, 55, 3))
        pose[1, 0, 2] = math.pi / 2
        pose.requires_grad_(True)
        translation = torch.tensor([[0., 0., 0.], [.20, .30, .40]], requires_grad=True)
        vertices = self.study.vertices(pose, translation)
        torch.testing.assert_close(vertices[0, 0], torch.tensor([-.10, -.10, -.60]))
        torch.testing.assert_close(vertices[1, 0], torch.tensor([-.80, .30, .40]))
        vertices[1, 0].square().sum().backward()
        self.assertTrue(torch.isfinite(pose.grad).all())
        self.assertGreater(pose.grad[1, 0].norm().item(), .01)

    def test_reference_contact_targets_do_not_pull_down_a_raised_foot(self):
        self.assertTrue(all(value.item() == 0. for value in self.study.losses(self.reference, self.reference).values()))
        moved = self.reference.clone()
        moved[0, [4, 5], 2] += .15
        self.assertEqual(self.study.losses(moved, self.reference)['sole_contact'].item(), 0.)
        moved[0, 2, 2] += .01
        self.assertAlmostEqual(self.study.losses(moved, self.reference)['sole_contact'].item(), .5, places=5)

    def test_seat_contact_requires_the_seat_footprint(self):
        shift = self.reference.clone()
        shift[0, 0, 0] = .25
        self.assertAlmostEqual(self.study.losses(shift, self.reference)['seat_contact'].item(), 2., places=5)
        reference_without_left_seat_contact = shift.clone()
        shift[0, 0, 0] += .02
        self.assertEqual(self.study.losses(shift, reference_without_left_seat_contact)['seat_contact'].item(), 0.)

    def test_collision_and_ground_penalties_have_an_escape_gradient(self):
        penetrating = self.reference.clone()
        penetrating[0, 6] = torch.tensor([0., 0., -.005])
        penetrating[0, 2, 2] = -.46
        penetrating.requires_grad_(True)
        losses = self.study.losses(penetrating, self.reference)
        self.assertAlmostEqual(losses['chair_penetration'].item(), .2401, places=5)
        self.assertAlmostEqual(losses['floor_penetration'].item(), .9801, places=5)
        (losses['chair_penetration'] + losses['floor_penetration']).backward()
        self.assertLess(penetrating.grad[0, 6, 2].item(), 0.)
        self.assertLess(penetrating.grad[0, 2, 2].item(), 0.)


if __name__ == '__main__':
    unittest.main()
