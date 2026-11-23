"""Check the translation and missing-view semantics of saved height inputs."""
import unittest

import torch

from prepare_estimated import floor_relative


class FloorRelativeTests(unittest.TestCase):
    def test_each_scene_gets_its_own_floor_and_mask(self):
        points = torch.zeros(2, 4, 3)
        points[..., 2] = torch.tensor([[.4, .6, .8, .325], [-.1, .2, .3, .6]])
        floors = torch.tensor([.5, -.2])
        available = torch.tensor([[True, True, False, True], [True, False, True, True]])
        expected = torch.tensor([[-.1, .1, 0., -.175], [.1, 0., .5, .8]])
        torch.testing.assert_close(floor_relative(points, floors, available), expected)


if __name__ == "__main__":
    unittest.main()
