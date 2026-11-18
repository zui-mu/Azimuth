import unittest
from types import SimpleNamespace

import torch

from scene_pose_study import paired_motion


class ScenePairingTests(unittest.TestCase):
    def test_displacement_uses_matched_ground_and_the_affected_wrist(self):
        actions = ('left', 'reach', 'ground', 'right')
        rows = [{'family': 'pair', 'action': action} for action in actions]
        truth = torch.zeros(4, 55, 3)
        truth[1, 21, 1] = .15
        wrists = truth[:, (20, 21), :].clone()
        states = torch.tensor([1, 0, 0, 2])
        valid = torch.ones(4, dtype=torch.bool)
        result = paired_motion(SimpleNamespace(rows=rows, ref_joints=truth), wrists, states, valid)
        self.assertEqual(result['reach_recovered'], 1)
        self.assertEqual(result['correct_foot_action_pairs'], 2)
        self.assertEqual(result['ground_and_reach_both_ground'], 1)
        wrists[1, 1, 1] *= -1
        reverse = paired_motion(SimpleNamespace(rows=rows, ref_joints=truth), wrists, states, valid)
        self.assertEqual(reverse['reach_recovered'], 0)


if __name__ == '__main__':
    unittest.main()
