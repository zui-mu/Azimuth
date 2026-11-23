import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from azimuth.body import BodyModel, JOINT_COUNT
from azimuth.collision import _body_regions
from foot_heights import FootPads, floor_heights, height_conditions


class FootHeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        root = Path(__file__).resolve().parents[3]
        cls.body = BodyModel(root / "model" / "smplx" / "SMPLX_NEUTRAL.npz")
        cls.measure = FootPads(cls.body)

    def test_matches_full_mesh_lowest_six_in_order(self):
        q = torch.zeros(2, JOINT_COUNT, 3)
        q[0, 7, 0] = .23
        q[1, 8, 2] = -.31
        t = torch.tensor([[0., 1., 0.], [.02, 1.02, .03]])
        expected = []
        with torch.no_grad():
            regions = _body_regions(self.body.template)
            for angles, translation in zip(q, t, strict=True):
                mesh, _ = self.body(angles, translation)
                pads = []
                for side in ("left", "right"):
                    for region in ("heel", "forefoot"):
                        vertices = mesh[regions[side][region]]
                        order = vertices[:, 2].topk(min(6, len(vertices)), largest=False).indices
                        pads.append(vertices[order].mean(dim=0))
                expected.append(torch.stack(pads))
            torch.testing.assert_close(self.measure(q, t), torch.stack(expected), rtol=1e-5, atol=2e-6)

    def test_scene_height_gradient_tracks_native_vertical_translation(self):
        q = torch.zeros(1, JOINT_COUNT, 3, requires_grad=True)
        t = torch.zeros(1, 3, requires_grad=True)
        self.measure(q, t)[0, 0, 2].backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        torch.testing.assert_close(t.grad, torch.tensor([[0., 1., 0.]]))

    def test_floor_relative_and_residual_features_are_registered(self):
        data = SimpleNamespace(
            q=torch.zeros(2, JOINT_COUNT, 3, dtype=torch.float64),
            assets={"upper": {"floor_z": .2}, "lower": {"floor_z": -.1}},
            items=[{"row": {"furniture": "lower"}}, {"row": {"furniture": "upper"}}],
        )
        base = torch.zeros((2, 4, 3), dtype=torch.float64)
        goal = base.clone()
        goal[1, 2, 2] = .02
        torch.testing.assert_close(floor_heights(data), torch.tensor([-.1, .2], dtype=torch.float64))
        relative = height_conditions(data, goal)
        torch.testing.assert_close(relative[0], torch.full((4,), .1, dtype=torch.float64))
        expected = torch.zeros((2, 4), dtype=torch.float64)
        expected[1, 2] = .02
        torch.testing.assert_close(height_conditions(data, goal, base), expected)


if __name__ == "__main__":
    unittest.main()
