import unittest

import torch

from replay_triplets import scene_joint_distances_mm


class SceneJointDistancesTest(unittest.TestCase):
    def test_measures_scene_translation_without_aligning_roots(self):
        original = torch.zeros(2, 22, 3)
        changed = original.clone()
        changed[0, :, 0] = .01
        changed[1, :11, 1] = .004
        torch.testing.assert_close(scene_joint_distances_mm(original, changed), torch.tensor([10., 2.]))

    def test_rejects_rows_that_cannot_be_matched(self):
        with self.assertRaises(ValueError):
            scene_joint_distances_mm(torch.zeros(2, 22, 3), torch.zeros(1, 22, 3))


if __name__ == "__main__":
    unittest.main()
