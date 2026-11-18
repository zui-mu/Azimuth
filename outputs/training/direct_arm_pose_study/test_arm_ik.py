from pathlib import Path
import unittest

import torch

from arm_ik import solve_arm_ik
from azimuth.body import BodyModel
from azimuth.training.pose_train import reconstruct_joints


JOINTS = [18, 19, 20, 21]
CONTROLLED = [16, 17, 18, 19]


class ArmIKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        project = Path(__file__).resolve().parents[3]
        cls.body = BodyModel(project / 'model' / 'smplx' / 'SMPLX_NEUTRAL.npz')

    def setUp(self):
        self.initial = torch.zeros(2, 55, 3)
        self.initial[:, 0] = torch.tensor([.12, .30, -.15])
        self.initial[:, 13] = torch.tensor([.12, -.22, .02])
        self.initial[:, 16] = torch.tensor([-.2, .15, -.30])
        self.initial[:, 17] = torch.tensor([.1, -.1, .30])
        self.initial[:, 18] = torch.tensor([.3, -.15, .25])
        self.initial[:, 19] = torch.tensor([.2, .1, -.45])
        self.initial[:, 20] = torch.tensor([.1, -.04, .08])
        self.translation = torch.tensor([[.04, .15, -.06], [.02, .07, -.01]])

    def points(self, pose):
        return reconstruct_joints(self.body, pose, self.translation)[:, JOINTS]

    def test_reachable_elbow_and_wrist_targets(self):
        target = self.initial.clone()
        target[0, CONTROLLED] += torch.tensor([[.1, -.65, -.5], [-.7, .25, .7], [.3, -.45, .2], [-.1, .6, -.3]])
        target[1, CONTROLLED] += torch.tensor([[.4, 1.05, .3], [.1, -.2, -.35], [-.2, .3, .7], [.15, .5, .05]])
        points = self.points(target)
        result = solve_arm_ik(self.body, self.initial, self.translation, points, torch.ones(2, 4))
        self.assertLess((self.points(result) - points).norm(dim=-1).max().item(), .004)
        fixed = [i for i in range(55) if i not in CONTROLLED]
        self.assertTrue(torch.equal(result[:, fixed], self.initial[:, fixed]))

    def test_wrist_only_recovers_bent_reach_from_straight_arm(self):
        initial = self.initial.clone()
        initial[:, CONTROLLED] = 0.
        target = initial.clone()
        target[:, 18, 2] = .95
        points = self.points(target)
        confidence = torch.tensor([[0., 0., 1., 0.], [0., 0., 1., 0.]])
        result = solve_arm_ik(self.body, initial, self.translation, points, confidence)
        self.assertLess((self.points(result)[:, 2] - points[:, 2]).norm(dim=-1).max().item(), .004)
        self.assertTrue(torch.equal(result[:, [17, 19]], initial[:, [17, 19]]))

    def test_missing_and_unreachable_points_stay_finite(self):
        points = self.points(self.initial)
        points[0] = float('nan')
        points[1, 2] += torch.tensor([2., 1., .5])
        confidence = torch.tensor([[1., 1., 1., 1.], [0., 0., 1., 0.]])
        result = solve_arm_ik(self.body, self.initial, self.translation, points, confidence)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.equal(result[0], self.initial[0]))
        self.assertTrue(torch.equal(result[:, [17, 19]], self.initial[:, [17, 19]]))


if __name__ == '__main__':
    unittest.main()
