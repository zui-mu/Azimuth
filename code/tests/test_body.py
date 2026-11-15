import unittest
from io import BytesIO

import numpy as np

from azimuth.body import BodyModel, JOINT_INDEX, load_pose, save_pose

import torch


class BodyModelTests(unittest.TestCase):
    def setUp(self):
        # Skin every vertex to the first child, whose rest joint is vertex 1.
        data = BytesIO()
        template = np.array([[0, 0, 0], [0, 1, 0], [1, 2, 0]], dtype=np.float32)
        regressor = np.zeros((55, 3), dtype=np.float32)
        regressor[:, 0] = 1
        regressor[1] = [0, 1, 0]
        weights = np.zeros((3, 55), dtype=np.float32)
        weights[:, 1] = 1
        parents = np.zeros((2, 55), dtype=int)
        parents[0, 0] = -1
        np.savez(
            data, v_template=template, f=np.array([[0, 1, 2]]),
            J_regressor=regressor, weights=weights, kintree_table=parents,
            posedirs=np.zeros((3, 3, 486), dtype=np.float32),
            hands_meanl=np.zeros(45), hands_meanr=np.zeros(45),
        )
        data.seek(0)
        self.model = BodyModel(data)

    def test_child_rotates_mesh_about_rest_joint_and_respects_chair_axes(self):
        pose = torch.zeros((55, 3))
        pose[JOINT_INDEX["left_hip"], 2] = np.pi / 2
        translation = torch.tensor([0.1, 0.2, 0.3])
        vertices, joints = self.model(pose, translation)
        np.testing.assert_allclose(vertices[2].numpy(), [0.9, 0.3, 2.2], atol=1e-6)
        np.testing.assert_allclose(joints[1].numpy(), [-0.1, 0.3, 1.2], atol=1e-6)

    def test_joint_only_path_matches_and_has_finite_gradient_at_zero_pose(self):
        pose = torch.zeros((55, 3), requires_grad=True)
        translation = torch.zeros(3, requires_grad=True)
        _, full_joints = self.model(pose, translation)
        vertices, joints = self.model(pose, translation, mesh=False)
        self.assertIsNone(vertices)
        torch.testing.assert_close(full_joints, joints)
        joints[1, 0].backward()
        self.assertTrue(torch.isfinite(pose.grad).all().item())
        self.assertAlmostEqual(pose.grad[0, 2].item(), 1.0)
        self.assertAlmostEqual(translation.grad[0].item(), -1.0)

    def test_pose_archive_roundtrip_preserves_literal_hand_axis_angles(self):
        pose = np.arange(165, dtype=np.float32).reshape(55, 3) / 1000
        translation = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        archive = BytesIO()
        save_pose(archive, pose, translation)
        archive.seek(0)
        read_pose, read_translation = load_pose(archive)
        np.testing.assert_array_equal(read_pose, pose)
        np.testing.assert_array_equal(read_translation, translation)

